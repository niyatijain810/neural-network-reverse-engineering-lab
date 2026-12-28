"""M2 screening engine: Gate 0, Direct Logit Attribution (DLA), Attribution Patching (AtP), and confirmation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
import torch
from safetensors.torch import save_file

from core.contracts import (
    collect_versions,
    utc_now_iso,
    write_run_manifest,
)
from core.metrics import Gate0Summary, evaluate_gate_0, logit_diff, normalized_recovery
from core.models import LoadedModel, tokenize_pairs_grouped
from core.patching import ComponentSpec, run_intervention


@dataclass
class Gate0RunResult:
    run_id: str
    model_id: str
    tier: str
    summary: Gate0Summary
    run_json_path: Path | None
    results_parquet_path: Path | None


def run_gate_0(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    behaviour_id: str,
    tier: str = "T1",
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> Gate0RunResult:
    """Run Gate 0 on a list of contrast prompt pairs and write run.json + results.parquet."""
    created_at = utc_now_iso()
    torch.manual_seed(seed)

    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )

    clean_lds = torch.zeros(grouped.total_pairs, dtype=torch.float32)  # shape: [N]
    corrupted_lds = torch.zeros(grouped.total_pairs, dtype=torch.float32)  # shape: [N]

    with torch.no_grad():
        for indices, sub_batch in grouped.groups:
            clean_logits = loaded.forward_logits(sub_batch.clean_tokens)  # [g, seq, vocab]
            corr_logits = loaded.forward_logits(sub_batch.corrupted_tokens)  # [g, seq, vocab]
            c_ld = logit_diff(
                clean_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids
            )  # [g]
            x_ld = logit_diff(
                corr_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids
            )  # [g]
            idx_t = torch.tensor(indices, dtype=torch.long)  # [g]
            clean_lds[idx_t] = c_ld.to("cpu")
            corrupted_lds[idx_t] = x_ld.to("cpu")

    summary = evaluate_gate_0(clean_lds, corrupted_lds, grouped.pair_ids)
    # Enrich per_prompt rows with prompts for inspection & parquet export
    for i, row in enumerate(summary.per_prompt):
        row["tier"] = tier
        row["clean_prompt"] = str(pairs[i]["clean"])
        row["corrupted_prompt"] = str(pairs[i]["corrupted"])

    run_id = f"gate-{loaded.spec.id}-{tier.lower()}-{uuid.uuid4().hex[:8]}"
    run_json_path: Path | None = None
    results_parquet_path: Path | None = None

    if artifacts_dir is not None:
        run_dir = Path(artifacts_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        results_parquet_path = run_dir / "results.parquet"
        pd.DataFrame(summary.per_prompt).to_parquet(results_parquet_path, index=False)

        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "behaviour_id": behaviour_id,
            "run_type": "gate",
            "model_id": loaded.spec.id,
            "model_revision": loaded.model_revision,
            "status": "completed",
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "seed": int(seed),
            "versions": collect_versions(),
            "data_hash": grouped.data_hash,
            "config": {
                "tier": tier,
                "clean_target": clean_target,
                "corrupted_target": corrupted_target,
                "total_pairs": grouped.total_pairs,
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": results_parquet_path.name,
            "evidence_level": "observed",
            "metrics": {
                "passed": summary.passed,
                "correct_sign_count": summary.correct_sign_count,
                "total_pairs": summary.total_pairs,
                "correct_sign_fraction": summary.correct_sign_fraction,
                "mean_clean_logit_diff": summary.mean_clean_logit_diff,
                "mean_corrupted_logit_diff": summary.mean_corrupted_logit_diff,
            },
            "error": None,
        }
        run_json_path = write_run_manifest(run_dir / "run.json", manifest)

    return Gate0RunResult(
        run_id=run_id,
        model_id=loaded.spec.id,
        tier=tier,
        summary=summary,
        run_json_path=run_json_path,
        results_parquet_path=results_parquet_path,
    )


@dataclass(frozen=True)
class RankedComponent:
    component: ComponentSpec
    score: float


@dataclass
class AttributionResult:
    run_id: str
    method: Literal["dla", "atp"]
    model_id: str
    tier: str
    head_scores: torch.Tensor  # shape: [n_layers, n_heads]
    mlp_scores: torch.Tensor  # shape: [n_layers]
    ranked_components: list[RankedComponent]
    run_json_path: Path | None
    tensors_path: Path | None
    results_parquet_path: Path | None


def _rank_components(
    head_scores: torch.Tensor,
    mlp_scores: torch.Tensor,
) -> list[RankedComponent]:
    """Rank all heads and MLP layers by absolute score descending (keeping signed score)."""
    assert head_scores.ndim == 2
    assert mlp_scores.ndim == 1
    n_layers, n_heads = head_scores.shape
    items: list[RankedComponent] = []
    for layer in range(n_layers):
        for head in range(n_heads):
            items.append(
                RankedComponent(
                    component=ComponentSpec(layer=layer, kind="head", index=head),
                    score=float(head_scores[layer, head].item()),
                )
            )
        items.append(
            RankedComponent(
                component=ComponentSpec(layer=layer, kind="mlp"),
                score=float(mlp_scores[layer].item()),
            )
        )
    return sorted(items, key=lambda x: abs(x.score), reverse=True)


def _save_attribution_artifacts(
    run_id: str,
    method: Literal["dla", "atp"],
    loaded: LoadedModel,
    behaviour_id: str,
    tier: str,
    data_hash: str,
    created_at: str,
    seed: int,
    head_scores: torch.Tensor,
    mlp_scores: torch.Tensor,
    ranked: list[RankedComponent],
    artifacts_dir: Path,
) -> tuple[Path, Path, Path]:
    run_dir = Path(artifacts_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    tensors_path = run_dir / "tensors.safetensors"
    results_parquet_path = run_dir / "results.parquet"

    save_file(
        {
            "head_scores": head_scores.contiguous().clone(),
            "mlp_scores": mlp_scores.contiguous().clone(),
        },
        str(tensors_path),
    )

    rows = [
        {
            "rank": idx + 1,
            "label": item.component.label(),
            "layer": item.component.layer,
            "kind": item.component.kind,
            "index": -1 if item.component.index is None else int(item.component.index),
            "score": item.score,
        }
        for idx, item in enumerate(ranked)
    ]
    pd.DataFrame(rows).to_parquet(results_parquet_path, index=False)

    manifest = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "behaviour_id": behaviour_id,
        "run_type": "attribution",
        "model_id": loaded.spec.id,
        "model_revision": loaded.model_revision,
        "status": "completed",
        "created_at": created_at,
        "completed_at": utc_now_iso(),
        "seed": int(seed),
        "versions": collect_versions(),
        "data_hash": data_hash,
        "config": {
            "method": method,
            "tier": tier,
            "n_layers": loaded.n_layers,
            "n_heads": loaded.n_heads,
        },
        "artifact_path": str(run_dir),
        "tensors_file": tensors_path.name,
        "results_file": results_parquet_path.name,
        "evidence_level": "observed",
        "metrics": {
            "top_5_components": [
                {"component": r.component.label(), "score": r.score} for r in ranked[:5]
            ],
        },
        "error": None,
    }
    run_json_path = write_run_manifest(run_dir / "run.json", manifest)
    return run_json_path, tensors_path, results_parquet_path


def run_direct_logit_attribution(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    behaviour_id: str,
    tier: str = "T1",
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> AttributionResult:
    """Direct Logit Attribution (DLA) at the last token position for every head and MLP layer.

    Projects (act_clean - act_corrupted) directly into the unembedding difference direction,
    scaled by clean final LayerNorm scale. Evidence level: observed.
    """
    created_at = utc_now_iso()
    torch.manual_seed(seed)

    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )

    head_sum = torch.zeros((loaded.n_layers, loaded.n_heads), dtype=torch.float32)  # [L, H]
    mlp_sum = torch.zeros((loaded.n_layers,), dtype=torch.float32)  # [L]

    needed_hooks = (
        {f"blocks.{l}.attn.hook_z" for l in range(loaded.n_layers)}
        | {f"blocks.{l}.hook_mlp_out" for l in range(loaded.n_layers)}
        | {"ln_final.hook_scale"}
    )
    W_O = loaded.model.W_O.detach().to(loaded.device)  # shape: [L, H, d_head, d_model]
    W_U = loaded.model.W_U.detach().to(loaded.device)  # shape: [d_model, vocab]

    with torch.no_grad():
        for _, sub_batch in grouped.groups:
            clean_dev = sub_batch.clean_tokens.to(loaded.device)  # [g, seq]
            corr_dev = sub_batch.corrupted_tokens.to(loaded.device)  # [g, seq]
            _, clean_cache = loaded.model.run_with_cache(
                clean_dev, names_filter=lambda n: n in needed_hooks
            )
            _, corr_cache = loaded.model.run_with_cache(
                corr_dev, names_filter=lambda n: n in needed_hooks
            )

            # Unembedding direction: [g, d_model]
            u_dir = (
                W_U[:, sub_batch.clean_target_ids.to(loaded.device)]
                - W_U[:, sub_batch.corrupted_target_ids.to(loaded.device)]
            ).T  # shape: [g, d_model]

            # Approximate final LayerNorm scaling using clean ln_final.hook_scale [g, seq, 1]
            if "ln_final.hook_scale" in clean_cache:
                ln_scale = clean_cache["ln_final.hook_scale"][:, -1, :].to(loaded.device)  # [g, 1]
                u_dir_scaled = u_dir / ln_scale.clamp(min=1e-6)  # [g, d_model]
            else:
                u_dir_scaled = u_dir  # [g, d_model]

            for layer in range(loaded.n_layers):
                z_clean = clean_cache[f"blocks.{layer}.attn.hook_z"][:, -1, :, :]  # [g, H, d_head]
                z_corr = corr_cache[f"blocks.{layer}.attn.hook_z"][:, -1, :, :]  # [g, H, d_head]
                dz = (z_clean - z_corr).to(loaded.device)  # [g, H, d_head]
                # Project each head through W_O[layer]: [g, H, d_model]
                d_head_out = torch.einsum("ghd,hdm->ghm", dz, W_O[layer])  # [g, H, d_model]
                head_dla = torch.einsum("ghm,gm->gh", d_head_out, u_dir_scaled)  # [g, H]
                head_sum[layer] += head_dla.sum(dim=0).to("cpu")

                m_clean = clean_cache[f"blocks.{layer}.hook_mlp_out"][:, -1, :]  # [g, d_model]
                m_corr = corr_cache[f"blocks.{layer}.hook_mlp_out"][:, -1, :]  # [g, d_model]
                dm = (m_clean - m_corr).to(loaded.device)  # [g, d_model]
                mlp_dla = (dm * u_dir_scaled).sum(dim=-1)  # [g]
                mlp_sum[layer] += float(mlp_dla.sum().item())

    head_scores = head_sum / float(grouped.total_pairs)  # [L, H]
    mlp_scores = mlp_sum / float(grouped.total_pairs)  # [L]
    ranked = _rank_components(head_scores, mlp_scores)

    run_id = f"dla-{loaded.spec.id}-{tier.lower()}-{uuid.uuid4().hex[:8]}"
    run_json_path = tensors_path = results_parquet_path = None
    if artifacts_dir is not None:
        run_json_path, tensors_path, results_parquet_path = _save_attribution_artifacts(
            run_id=run_id,
            method="dla",
            loaded=loaded,
            behaviour_id=behaviour_id,
            tier=tier,
            data_hash=grouped.data_hash,
            created_at=created_at,
            seed=seed,
            head_scores=head_scores,
            mlp_scores=mlp_scores,
            ranked=ranked,
            artifacts_dir=artifacts_dir,
        )

    return AttributionResult(
        run_id=run_id,
        method="dla",
        model_id=loaded.spec.id,
        tier=tier,
        head_scores=head_scores,
        mlp_scores=mlp_scores,
        ranked_components=ranked,
        run_json_path=run_json_path,
        tensors_path=tensors_path,
        results_parquet_path=results_parquet_path,
    )


def run_attribution_patching(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    behaviour_id: str,
    tier: str = "T1",
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> AttributionResult:
    """First-order Attribution Patching (AtP): grad_corrupted(metric) * (act_clean - act_corrupted).

    Ranks all heads and MLP layers in 2 forward passes + 1 backward pass per length bucket.
    Evidence level: observed (approximation; must be confirmed by real activation patching).
    """
    created_at = utc_now_iso()
    torch.manual_seed(seed)

    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )

    head_sum = torch.zeros((loaded.n_layers, loaded.n_heads), dtype=torch.float32)  # [L, H]
    mlp_sum = torch.zeros((loaded.n_layers,), dtype=torch.float32)  # [L]

    z_hooks = [f"blocks.{l}.attn.hook_z" for l in range(loaded.n_layers)]
    mlp_hooks = [f"blocks.{l}.hook_mlp_out" for l in range(loaded.n_layers)]
    all_hooks = set(z_hooks + mlp_hooks)

    for _, sub_batch in grouped.groups:
        clean_dev = sub_batch.clean_tokens.to(loaded.device)  # [g, seq]
        corr_dev = sub_batch.corrupted_tokens.to(loaded.device)  # [g, seq]

        # 1. Clean forward pass (no grad)
        with torch.no_grad():
            _, clean_cache = loaded.model.run_with_cache(
                clean_dev, names_filter=lambda n: n in all_hooks
            )

        # 2. Corrupted forward + backward pass capturing activations and their gradients
        corr_acts: dict[str, torch.Tensor] = {}

        def _make_capture(name: str):
            def _cap(act: torch.Tensor, hook: object) -> torch.Tensor:
                act.retain_grad()
                corr_acts[name] = act
                return act

            return _cap

        fwd_hooks = [(name, _make_capture(name)) for name in sorted(all_hooks)]
        loaded.model.zero_grad(set_to_none=True)

        corr_logits = loaded.model.run_with_hooks(corr_dev, fwd_hooks=fwd_hooks)  # [g, seq, vocab]
        corr_ld = logit_diff(
            corr_logits, sub_batch.clean_target_ids, sub_batch.corrupted_target_ids
        )  # [g]
        loss = corr_ld.sum()
        loss.backward()

        with torch.no_grad():
            for layer in range(loaded.n_layers):
                z_name = f"blocks.{layer}.attn.hook_z"
                z_corr = corr_acts[z_name]  # [g, seq, H, d_head]
                assert z_corr.grad is not None, f"Missing gradient for {z_name}"
                z_diff = clean_cache[z_name].to(z_corr.device) - z_corr.detach()  # [g, seq, H, d_head]
                # Sum over batch, seq, d_head -> [H]
                head_atp = (z_corr.grad * z_diff).sum(dim=(0, 1, 3))  # [H]
                head_sum[layer] += head_atp.to("cpu")

                m_name = f"blocks.{layer}.hook_mlp_out"
                m_corr = corr_acts[m_name]  # [g, seq, d_model]
                assert m_corr.grad is not None, f"Missing gradient for {m_name}"
                m_diff = clean_cache[m_name].to(m_corr.device) - m_corr.detach()  # [g, seq, d_model]
                mlp_atp = float((m_corr.grad * m_diff).sum().item())
                mlp_sum[layer] += mlp_atp

        loaded.model.zero_grad(set_to_none=True)

    head_scores = head_sum / float(grouped.total_pairs)  # [L, H]
    mlp_scores = mlp_sum / float(grouped.total_pairs)  # [L]
    ranked = _rank_components(head_scores, mlp_scores)

    run_id = f"atp-{loaded.spec.id}-{tier.lower()}-{uuid.uuid4().hex[:8]}"
    run_json_path = tensors_path = results_parquet_path = None
    if artifacts_dir is not None:
        run_json_path, tensors_path, results_parquet_path = _save_attribution_artifacts(
            run_id=run_id,
            method="atp",
            loaded=loaded,
            behaviour_id=behaviour_id,
            tier=tier,
            data_hash=grouped.data_hash,
            created_at=created_at,
            seed=seed,
            head_scores=head_scores,
            mlp_scores=mlp_scores,
            ranked=ranked,
            artifacts_dir=artifacts_dir,
        )

    return AttributionResult(
        run_id=run_id,
        method="atp",
        model_id=loaded.spec.id,
        tier=tier,
        head_scores=head_scores,
        mlp_scores=mlp_scores,
        ranked_components=ranked,
        run_json_path=run_json_path,
        tensors_path=tensors_path,
        results_parquet_path=results_parquet_path,
    )


def confirm_components_by_patching(
    loaded: LoadedModel,
    pairs: list[dict[str, Any]],
    clean_target: str,
    corrupted_target: str,
    components: Sequence[ComponentSpec],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Confirm nominated components with real activation patching (clean -> corrupted) across all pairs."""
    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=clean_target,
        default_corrupted_target=corrupted_target,
    )

    results: list[dict[str, Any]] = []
    for comp in components:
        clean_total = 0.0
        corr_total = 0.0
        int_total = 0.0
        for _, sub_batch in grouped.groups:
            n = int(sub_batch.clean_tokens.shape[0])
            out = run_intervention(
                loaded=loaded,
                batch=sub_batch,
                components=[comp],
                method="patch",
                positions="all",
                artifacts_dir=None,
                seed=seed,
            )
            clean_total += out.clean_metric * n
            corr_total += out.corrupted_metric * n
            int_total += out.intervened_metric * n

        n_all = float(grouped.total_pairs)
        clean_m = clean_total / n_all
        corr_m = corr_total / n_all
        int_m = int_total / n_all
        results.append(
            {
                "component": comp.label(),
                "clean_metric": clean_m,
                "corrupted_metric": corr_m,
                "intervened_metric": int_m,
                "delta_logit_diff": int_m - corr_m,
                "recovery": normalized_recovery(int_m, corr_m, clean_m),
                "evidence_level": "tested",
            }
        )
    return results
