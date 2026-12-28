"""M5 engine: pretrained SAE loading, reconstruction quality, feature browser, and live feature steering."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from sae_lens import SAE
from sae_lens.loading.pretrained_saes_directory import get_pretrained_saes_directory

from core.contracts import (
    collect_versions,
    compute_data_hash,
    get_model_spec,
    utc_now_iso,
    write_run_manifest,
)
from core.metrics import logit_diff
from core.models import LoadedModel, tokenize_pairs_grouped

_SAE_CACHE: dict[tuple[str, str, str], Any] = {}


def list_available_saes(model_id: str) -> list[dict[str, Any]]:
    """List available pretrained SAE IDs and hook points for an allow-listed model."""
    spec = get_model_spec(model_id)
    if not spec.pretrained_sae_release:
        return []
    directory = get_pretrained_saes_directory()
    rel = directory.get(spec.pretrained_sae_release)
    if rel is None:
        return []

    out: list[dict[str, Any]] = []
    for sae_id, folder in rel.saes_map.items():
        if sae_id.endswith(".hook_resid_post") and sae_id.startswith("blocks."):
            layer = int(sae_id.split(".")[1])
            out.append(
                {
                    "layer": layer,
                    "sae_id": sae_id,
                    "hook_name": sae_id,
                    "folder": folder,
                    "release": spec.pretrained_sae_release,
                    "repo_id": rel.repo_id,
                }
            )
    return sorted(out, key=lambda item: item["layer"])


def load_pretrained_sae(model_id: str, layer: int, device: str = "cpu") -> tuple[Any, str, str]:
    """Load and cache the pretrained residual-stream SAE for (model_id, layer).

    Returns (sae, release, hook_name).
    """
    spec = get_model_spec(model_id)
    if not spec.pretrained_sae_release:
        raise ValueError(f"No pretrained SAE release configured for model '{model_id}'.")

    hook_name = f"blocks.{layer}.hook_resid_post"
    available = {item["sae_id"] for item in list_available_saes(model_id)}
    if hook_name not in available:
        raise ValueError(
            f"No pretrained SAE for {model_id} layer {layer} (expected {hook_name}; available={sorted(available)})."
        )

    cache_key = (spec.pretrained_sae_release, hook_name, device)
    if cache_key not in _SAE_CACHE:
        loaded_sae = SAE.from_pretrained(
            release=spec.pretrained_sae_release,
            sae_id=hook_name,
            device=device,
        )
        sae = loaded_sae[0] if isinstance(loaded_sae, tuple) else loaded_sae
        sae.eval()
        _SAE_CACHE[cache_key] = sae
    return _SAE_CACHE[cache_key], spec.pretrained_sae_release, hook_name


def _compute_reconstruction_quality(
    sae: Any,
    acts: torch.Tensor,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Encode/decode activations and compute real reconstruction quality metrics.

    Shapes:
        acts: [N, d_model]
        returns (quality_dict, features [N, d_sae])
    """
    assert acts.ndim == 2, f"Expected acts [N, d_model], got {tuple(acts.shape)}"
    with torch.no_grad():
        feats = sae.encode(acts)  # shape: [N, d_sae]
        recon = sae.decode(feats)  # shape: [N, d_model]
        mse = float((acts - recon).pow(2).mean().item())
        var = float((acts - acts.mean(dim=0, keepdim=True)).pow(2).mean().item())
        fvu = mse / max(var, 1e-8)
        explained_variance = 1.0 - fvu
        cos_sim = float(torch.nn.functional.cosine_similarity(acts, recon, dim=-1).mean().item())
        l0 = float((feats > 0).float().sum(dim=-1).mean().item())

    if cos_sim >= 0.85 and explained_variance >= 0.60:
        status = "good"
        warning = None
    elif cos_sim >= 0.70 and explained_variance >= 0.35:
        status = "moderate"
        warning = "SAE reconstruction quality is moderate; treat feature interpretations with caution."
    else:
        status = "poor"
        warning = "SAE reconstruction quality is poor on these prompts — these features are unreliable."

    return (
        {
            "explained_variance": explained_variance,
            "cosine_similarity": cos_sim,
            "mse": mse,
            "l0_sparsity": l0,
            "d_sae": int(feats.shape[-1]),
            "quality_status": status,
            "warning": warning,
        },
        feats,
    )


def inspect_layer_features(
    loaded: LoadedModel,
    layer: int,
    pairs: list[dict[str, Any]],
    behaviour_id: str | None = None,
    top_k: int = 24,
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect a layer's pretrained SAE: reconstruction quality + top differential features (Observed)."""
    created_at = utc_now_iso()
    sae, release, hook_name = load_pretrained_sae(loaded.spec.id, layer, device=loaded.device)

    clean_all_acts: list[torch.Tensor] = []
    corr_all_acts: list[torch.Tensor] = []
    clean_last_acts: list[torch.Tensor] = []
    corr_last_acts: list[torch.Tensor] = []

    with torch.no_grad():
        for pair in pairs:
            c_toks = loaded.tokenizer(pair["clean"], return_tensors="pt")["input_ids"].to(loaded.device)  # [1, seq]
            x_toks = loaded.tokenizer(pair["corrupted"], return_tensors="pt")["input_ids"].to(loaded.device)  # [1, seq]
            _, c_cache = loaded.model.run_with_cache(c_toks, names_filter=lambda n: n == hook_name)
            _, x_cache = loaded.model.run_with_cache(x_toks, names_filter=lambda n: n == hook_name)
            c_act = c_cache[hook_name][0].detach()  # [seq, d_model]
            x_act = x_cache[hook_name][0].detach()  # [seq, d_model]
            clean_all_acts.append(c_act)
            corr_all_acts.append(x_act)
            clean_last_acts.append(c_act[-1:])  # [1, d_model]
            corr_last_acts.append(x_act[-1:])  # [1, d_model]

    all_x = torch.cat(clean_all_acts + corr_all_acts, dim=0)  # [N_tokens, d_model]
    quality, _ = _compute_reconstruction_quality(sae, all_x)

    with torch.no_grad():
        c_last_feats = sae.encode(torch.cat(clean_last_acts, dim=0))  # [N_pairs, d_sae]
        x_last_feats = sae.encode(torch.cat(corr_last_acts, dim=0))  # [N_pairs, d_sae]
        c_mean = c_last_feats.mean(dim=0)  # [d_sae]
        x_mean = x_last_feats.mean(dim=0)  # [d_sae]
        diff = c_mean - x_mean  # [d_sae]
        max_act = torch.maximum(c_last_feats.max(dim=0).values, x_last_feats.max(dim=0).values)  # [d_sae]
        top_vals, top_indices = torch.topk(diff.abs(), k=min(top_k, int(diff.shape[0])))

    features: list[dict[str, Any]] = []
    for idx_t in top_indices.tolist():
        features.append(
            {
                "layer": layer,
                "index": int(idx_t),
                "mean_clean": float(c_mean[idx_t].item()),
                "mean_corrupted": float(x_mean[idx_t].item()),
                "diff": float(diff[idx_t].item()),
                "max_activation": float(max_act[idx_t].item()),
            }
        )

    run_id = f"sae-l{layer}-{uuid.uuid4().hex[:8]}"
    if artifacts_dir is not None:
        run_dir = Path(artifacts_dir) / run_id
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "behaviour_id": behaviour_id,
            "run_type": "sae_inspect",
            "model_id": loaded.spec.id,
            "model_revision": loaded.model_revision,
            "status": "completed",
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "seed": int(seed),
            "versions": collect_versions(),
            "data_hash": compute_data_hash(pairs),
            "config": {
                "release": release,
                "hook_name": hook_name,
                "layer": layer,
                "top_k": top_k,
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": None,
            "evidence_level": "observed",
            "metrics": {
                "reconstruction_quality": quality,
                "top_feature_index": features[0]["index"] if features else None,
            },
            "error": None,
        }
        write_run_manifest(run_dir / "run.json", manifest)

    return {
        "run_id": run_id,
        "layer": layer,
        "release": release,
        "hook_name": hook_name,
        "reconstruction_quality": quality,
        "features": features,
        "evidence_level": "observed",
    }


def get_feature_detail(
    loaded: LoadedModel,
    layer: int,
    index: int,
    pairs: list[dict[str, Any]],
    top_tokens: int = 10,
    top_snippets: int = 8,
) -> dict[str, Any]:
    """Return top activating token-shaded snippets, promoted tokens, and reconstruction quality (Observed)."""
    sae, release, hook_name = load_pretrained_sae(loaded.spec.id, layer, device=loaded.device)
    d_sae = int(sae.W_dec.shape[0])
    if index < 0 or index >= d_sae:
        raise IndexError(f"Feature index {index} out of range [0, {d_sae}).")

    snippets: list[dict[str, Any]] = []
    all_acts: list[torch.Tensor] = []

    with torch.no_grad():
        for pair in pairs:
            for side in ("clean", "corrupted"):
                text = pair[side]
                toks = loaded.tokenizer(text, return_tensors="pt")["input_ids"].to(loaded.device)  # [1, seq]
                _, cache = loaded.model.run_with_cache(toks, names_filter=lambda n: n == hook_name)
                act = cache[hook_name][0].detach()  # [seq, d_model]
                all_acts.append(act)
                feats = sae.encode(act)  # [seq, d_sae]
                f_vals = feats[:, index].detach().to("cpu").tolist()
                str_toks = [loaded.tokenizer.decode([tid]) for tid in toks[0].tolist()]
                max_v = max(f_vals) if f_vals else 0.0
                snippets.append(
                    {
                        "pair_id": pair.get("id", ""),
                        "side": side,
                        "text": text,
                        "tokens": str_toks,
                        "activations": [float(v) for v in f_vals],
                        "max_activation": float(max_v),
                    }
                )

        quality, _ = _compute_reconstruction_quality(sae, torch.cat(all_acts, dim=0))

        # Promoted tokens via decoder direction projected through W_U: [d_model] @ [d_model, vocab] -> [vocab]
        dec_vec = sae.W_dec[index].detach().to(loaded.device)  # [d_model]
        W_U = loaded.model.W_U.detach().to(loaded.device)  # [d_model, vocab]
        logit_effects = dec_vec @ W_U  # [vocab]
        pos_vals, pos_ids = torch.topk(logit_effects, k=top_tokens)
        neg_vals, neg_ids = torch.topk(-logit_effects, k=top_tokens)

        promoted = [
            {"token": loaded.tokenizer.decode([tid]), "weight": float(val)}
            for tid, val in zip(pos_ids.tolist(), pos_vals.tolist())
        ]
        suppressed = [
            {"token": loaded.tokenizer.decode([tid]), "weight": float(-val)}
            for tid, val in zip(neg_ids.tolist(), neg_vals.tolist())
        ]

    snippets.sort(key=lambda s: s["max_activation"], reverse=True)
    return {
        "layer": layer,
        "index": index,
        "release": release,
        "hook_name": hook_name,
        "reconstruction_quality": quality,
        "top_snippets": snippets[:top_snippets],
        "promoted_tokens": promoted,
        "suppressed_tokens": suppressed,
        "evidence_level": "observed",
    }


def steer_sae_feature(
    loaded: LoadedModel,
    layer: int,
    index: int,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    scale: float = 0.0,
    behaviour_id: str | None = None,
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Suppress (scale=0.0) or amplify (scale>1.0) an SAE feature live in the residual stream (Tested)."""
    created_at = utc_now_iso()
    sae, release, hook_name = load_pretrained_sae(loaded.spec.id, layer, device=loaded.device)
    dec_vec = sae.W_dec[index].detach().to(loaded.device)  # [d_model]

    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )

    clean_sum = 0.0
    corr_sum = 0.0
    steered_sum = 0.0
    per_prompt: list[dict[str, Any]] = [{} for _ in range(grouped.total_pairs)]

    def _steer_hook(act: torch.Tensor, hook: object) -> torch.Tensor:
        # act shape: [batch, seq, d_model]
        assert act.ndim == 3
        feats = sae.encode(act)  # [batch, seq, d_sae]
        f_act = feats[:, :, index]  # [batch, seq]
        delta = ((scale - 1.0) * f_act).unsqueeze(-1) * dec_vec.to(act.device)  # [batch, seq, d_model]
        return act + delta

    with torch.no_grad():
        for indices, sub_batch in grouped.groups:
            n = int(sub_batch.clean_tokens.shape[0])
            c_logits = loaded.forward_logits(sub_batch.clean_tokens)  # [g, seq, vocab]
            x_logits = loaded.forward_logits(sub_batch.corrupted_tokens)  # [g, seq, vocab]
            s_logits = loaded.model.run_with_hooks(
                sub_batch.clean_tokens.to(loaded.device),
                fwd_hooks=[(hook_name, _steer_hook)],
            )  # [g, seq, vocab]

            c_ld = logit_diff(c_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids).to("cpu")
            x_ld = logit_diff(x_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids).to("cpu")
            s_ld = logit_diff(s_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids).to("cpu")

            clean_sum += float(c_ld.sum().item())
            corr_sum += float(x_ld.sum().item())
            steered_sum += float(s_ld.sum().item())
            for local_i, global_i in enumerate(indices):
                before = float(c_ld[local_i].item())
                after = float(s_ld[local_i].item())
                per_prompt[global_i] = {
                    "pair_id": pairs[global_i].get("id", f"pair-{global_i}"),
                    "clean_prompt": pairs[global_i]["clean"],
                    "before": before,
                    "after": after,
                    "change": after - before,
                }

    n_all = float(grouped.total_pairs)
    clean_mean = clean_sum / n_all
    corr_mean = corr_sum / n_all
    steered_mean = steered_sum / n_all

    run_id = f"steer-l{layer}-f{index}-{uuid.uuid4().hex[:8]}"
    if artifacts_dir is not None:
        run_dir = Path(artifacts_dir) / run_id
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "behaviour_id": behaviour_id,
            "run_type": "intervention",
            "model_id": loaded.spec.id,
            "model_revision": loaded.model_revision,
            "status": "completed",
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "seed": int(seed),
            "versions": collect_versions(),
            "data_hash": grouped.data_hash,
            "config": {
                "release": release,
                "hook_name": hook_name,
                "layer": layer,
                "feature_index": index,
                "scale": scale,
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": None,
            "evidence_level": "tested",
            "metrics": {
                "clean_metric": clean_mean,
                "corrupted_metric": corr_mean,
                "steered_metric": steered_mean,
                "delta_logit_diff": steered_mean - clean_mean,
            },
            "error": None,
        }
        write_run_manifest(run_dir / "run.json", manifest)

    return {
        "run_id": run_id,
        "layer": layer,
        "index": index,
        "scale": scale,
        "clean_metric": clean_mean,
        "corrupted_metric": corr_mean,
        "steered_metric": steered_mean,
        "delta_logit_diff": steered_mean - clean_mean,
        "per_prompt": per_prompt,
        "evidence_level": "tested",
    }
