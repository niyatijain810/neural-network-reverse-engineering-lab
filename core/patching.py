"""Causal interventions: activation patching, ablation, topology checks, and head screening."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import torch

from core.contracts import (
    ModelSpec,
    collect_versions,
    utc_now_iso,
    write_run_manifest,
)
from core.metrics import logit_diff, normalized_recovery
from core.models import LoadedModel, TokenizedBatch

ComponentKind = Literal["head", "mlp", "resid_pre", "resid_post"]
InterventionMethod = Literal["patch", "resample", "zero"]
PositionsSpec = Literal["all", "last"] | Sequence[int]


@dataclass(frozen=True)
class ComponentSpec:
    layer: int
    kind: ComponentKind
    index: int | None = None

    def label(self) -> str:
        if self.kind == "head":
            return f"L{self.layer}.H{self.index}"
        if self.kind == "mlp":
            return f"L{self.layer}.MLP"
        return f"L{self.layer}.{self.kind}"

    def hook_name(self) -> str:
        if self.kind == "head":
            if self.index is None:
                raise ValueError("Head component requires an explicit head index.")
            return f"blocks.{self.layer}.attn.hook_z"
        if self.kind == "mlp":
            return f"blocks.{self.layer}.hook_mlp_out"
        if self.kind == "resid_pre":
            return f"blocks.{self.layer}.hook_resid_pre"
        if self.kind == "resid_post":
            return f"blocks.{self.layer}.hook_resid_post"
        raise ValueError(f"Unsupported component kind: {self.kind}")

    def to_dict(self) -> dict[str, int | str | None]:
        return {"layer": self.layer, "kind": self.kind, "index": self.index}


def is_valid_edge(spec: ModelSpec, source: ComponentSpec, target: ComponentSpec) -> bool:
    """Validate whether a causal edge source -> target is structurally possible.

    Pythia runs attention and MLP in parallel within a layer: a head at layer L
    cannot feed the MLP at layer L. GPT-2 is sequential, so head(L) -> mlp(L) is valid.
    """
    if target.layer < source.layer:
        return False
    if target.layer > source.layer:
        return True
    # Same layer
    if spec.parallel_attn_mlp:
        # In parallel architectures, neither attn -> mlp nor mlp -> attn within the same layer
        return False
    # Sequential transformer: resid_pre -> head -> mlp -> resid_post
    order = {"resid_pre": 0, "head": 1, "mlp": 2, "resid_post": 3}
    return order[source.kind] < order[target.kind]


def _resolve_positions(positions: PositionsSpec, seq_len: int) -> list[int]:
    if positions == "all":
        return list(range(seq_len))
    if positions == "last":
        return [seq_len - 1]
    resolved = [int(p) if int(p) >= 0 else seq_len + int(p) for p in positions]
    for p in resolved:
        if p < 0 or p >= seq_len:
            raise IndexError(f"Position {p} out of range for sequence length {seq_len}")
    return resolved


def identity_patch(
    loaded: LoadedModel,
    tokens: torch.Tensor,
    layer: int,
    hook_kind: Literal["resid_pre", "resid_post"] = "resid_post",
) -> torch.Tensor:
    """Known-answer primitive: patch a run with its own activations at `layer`.

    Shapes:
        tokens: [batch, seq]
        returns: [batch, seq, vocab]
    """
    assert tokens.ndim == 2, f"Expected tokens [batch, seq], got {tuple(tokens.shape)}"
    hook_name = f"blocks.{layer}.hook_{hook_kind}"
    tokens_dev = tokens.to(loaded.device)  # shape: [batch, seq]

    with torch.no_grad():
        _, cache = loaded.model.run_with_cache(
            tokens_dev,
            names_filter=lambda name: name == hook_name,
        )
        saved_act = cache[hook_name].clone()  # shape: [batch, seq, d_model]

        def _patch_fn(act: torch.Tensor, hook: object) -> torch.Tensor:
            assert act.shape == saved_act.shape
            return saved_act

        patched_logits = loaded.model.run_with_hooks(
            tokens_dev,
            fwd_hooks=[(hook_name, _patch_fn)],
        )  # shape: [batch, seq, vocab]

    return patched_logits


def full_residual_patch(
    loaded: LoadedModel,
    clean_tokens: torch.Tensor,
    corrupted_tokens: torch.Tensor,
    layer: int,
    hook_kind: Literal["resid_pre", "resid_post"] = "resid_post",
) -> torch.Tensor:
    """Known-answer primitive: patch every residual stream position at `layer` from clean into corrupted.

    Shapes:
        clean_tokens: [batch, seq]
        corrupted_tokens: [batch, seq]
        returns: [batch, seq, vocab]
    """
    assert clean_tokens.ndim == 2 and corrupted_tokens.ndim == 2
    assert clean_tokens.shape == corrupted_tokens.shape
    hook_name = f"blocks.{layer}.hook_{hook_kind}"

    clean_dev = clean_tokens.to(loaded.device)  # shape: [batch, seq]
    corrupted_dev = corrupted_tokens.to(loaded.device)  # shape: [batch, seq]

    with torch.no_grad():
        _, clean_cache = loaded.model.run_with_cache(
            clean_dev,
            names_filter=lambda name: name == hook_name,
        )
        clean_resid = clean_cache[hook_name].clone()  # shape: [batch, seq, d_model]

        def _replace_all(act: torch.Tensor, hook: object) -> torch.Tensor:
            assert act.shape == clean_resid.shape
            return clean_resid

        patched_logits = loaded.model.run_with_hooks(
            corrupted_dev,
            fwd_hooks=[(hook_name, _replace_all)],
        )  # shape: [batch, seq, vocab]

    return patched_logits


def _build_fwd_hooks(
    components: Sequence[ComponentSpec],
    method: InterventionMethod,
    pos_indices: list[int],
    source_cache: dict[str, torch.Tensor] | None,
    batch_size: int,
    seed: int,
) -> list[tuple[str, object]]:
    """Build forward hook list for patching, resample ablation, or zero ablation."""
    by_hook: dict[str, list[ComponentSpec]] = {}
    for comp in components:
        by_hook.setdefault(comp.hook_name(), []).append(comp)

    gen = torch.Generator()
    gen.manual_seed(seed)
    if batch_size > 1:
        # Derangement-style cyclic shift / random permutation for resample ablation
        perm = torch.roll(torch.arange(batch_size), shifts=1)  # shape: [batch]
    else:
        perm = torch.arange(batch_size)  # shape: [batch]

    fwd_hooks: list[tuple[str, object]] = []
    for hook_name, comps in by_hook.items():
        if method in ("patch", "resample") and (source_cache is None or hook_name not in source_cache):
            raise KeyError(f"Missing cached activation '{hook_name}' for method '{method}'")

        src_tensor = source_cache[hook_name] if source_cache is not None and hook_name in source_cache else None

        def _make_hook(
            hook_comps: list[ComponentSpec],
            src: torch.Tensor | None,
        ):
            def _hook_fn(act: torch.Tensor, hook: object) -> torch.Tensor:
                patched = act.clone()
                pos_t = torch.tensor(pos_indices, dtype=torch.long, device=act.device)  # shape: [n_pos]

                for comp in hook_comps:
                    if comp.kind == "head":
                        # act shape: [batch, seq, n_heads, d_head]
                        assert act.ndim == 4, f"Expected hook_z [batch, seq, n_heads, d_head], got {tuple(act.shape)}"
                        h = int(comp.index)  # type: ignore[arg-type]
                        if method == "zero":
                            patched[:, pos_t, h, :] = 0.0
                        elif method == "patch":
                            assert src is not None
                            src_dev = src.to(act.device)  # shape: [batch, seq, n_heads, d_head]
                            patched[:, pos_t, h, :] = src_dev[:, pos_t, h, :]
                        elif method == "resample":
                            assert src is not None
                            src_dev = src.to(act.device)  # shape: [batch, seq, n_heads, d_head]
                            patched[:, pos_t, h, :] = src_dev[perm.to(act.device)][:, pos_t, h, :]
                    else:
                        # act shape: [batch, seq, d_model]
                        assert act.ndim == 3, f"Expected [batch, seq, d_model], got {tuple(act.shape)}"
                        if method == "zero":
                            patched[:, pos_t, :] = 0.0
                        elif method == "patch":
                            assert src is not None
                            src_dev = src.to(act.device)  # shape: [batch, seq, d_model]
                            patched[:, pos_t, :] = src_dev[:, pos_t, :]
                        elif method == "resample":
                            assert src is not None
                            src_dev = src.to(act.device)  # shape: [batch, seq, d_model]
                            patched[:, pos_t, :] = src_dev[perm.to(act.device)][:, pos_t, :]
                return patched

            return _hook_fn

        fwd_hooks.append((hook_name, _make_hook(comps, src_tensor)))
    return fwd_hooks


@dataclass
class InterventionOutput:
    run_id: str
    components: list[ComponentSpec]
    method: InterventionMethod
    clean_metric: float
    corrupted_metric: float
    intervened_metric: float
    recovery: float
    per_prompt: list[dict[str, float | str]]
    run_json_path: Path | None


def run_intervention(
    loaded: LoadedModel,
    batch: TokenizedBatch,
    components: Sequence[ComponentSpec],
    method: InterventionMethod = "patch",
    positions: PositionsSpec = "all",
    artifacts_dir: Path | None = None,
    behaviour_id: str | None = None,
    seed: int = 42,
) -> InterventionOutput:
    """Run one causal intervention (patch clean -> corrupted, or resample/zero ablate clean).

    - method='patch': runs corrupted prompt while patching chosen components from clean cache.
    - method='resample' or 'zero': runs clean prompt while ablating chosen components.
    """
    if not components:
        raise ValueError("At least one component must be specified for an intervention.")

    created_at = utc_now_iso()
    seq_len = int(batch.clean_tokens.shape[1])
    batch_size = int(batch.clean_tokens.shape[0])
    pos_indices = _resolve_positions(positions, seq_len)

    needed_hooks = {comp.hook_name() for comp in components}
    clean_dev = batch.clean_tokens.to(loaded.device)  # shape: [batch, seq]
    corrupted_dev = batch.corrupted_tokens.to(loaded.device)  # shape: [batch, seq]

    with torch.no_grad():
        clean_logits, clean_cache = loaded.model.run_with_cache(
            clean_dev,
            names_filter=lambda name: name in needed_hooks,
        )  # clean_logits: [batch, seq, vocab]
        corrupted_logits = loaded.model(corrupted_dev)  # shape: [batch, seq, vocab]

        clean_ld = logit_diff(
            clean_logits, batch.clean_target_ids, batch.corrupted_target_ids
        )  # shape: [batch]
        corrupted_ld = logit_diff(
            corrupted_logits, batch.clean_target_ids, batch.corrupted_target_ids
        )  # shape: [batch]

        if method == "patch":
            base_tokens = corrupted_dev
            source_cache = {k: clean_cache[k] for k in needed_hooks}
        elif method == "resample":
            base_tokens = clean_dev
            _, corr_cache = loaded.model.run_with_cache(
                corrupted_dev,
                names_filter=lambda name: name in needed_hooks,
            )
            source_cache = {k: corr_cache[k] for k in needed_hooks}
        else:
            base_tokens = clean_dev
            source_cache = None

        fwd_hooks = _build_fwd_hooks(
            components=components,
            method=method,
            pos_indices=pos_indices,
            source_cache=source_cache,
            batch_size=batch_size,
            seed=seed,
        )
        intervened_logits = loaded.model.run_with_hooks(
            base_tokens,
            fwd_hooks=fwd_hooks,
        )  # shape: [batch, seq, vocab]
        intervened_ld = logit_diff(
            intervened_logits, batch.clean_target_ids, batch.corrupted_target_ids
        )  # shape: [batch]

    clean_mean = float(clean_ld.mean().item())
    corrupted_mean = float(corrupted_ld.mean().item())
    intervened_mean = float(intervened_ld.mean().item())
    rec = normalized_recovery(intervened_mean, corrupted_mean, clean_mean)

    per_prompt: list[dict[str, float | str]] = []
    for i, pid in enumerate(batch.pair_ids):
        before = float(corrupted_ld[i].item()) if method == "patch" else float(clean_ld[i].item())
        after = float(intervened_ld[i].item())
        per_prompt.append(
            {
                "pair_id": pid,
                "clean": float(clean_ld[i].item()),
                "corrupted": float(corrupted_ld[i].item()),
                "before": before,
                "after": after,
                "change": after - before,
            }
        )

    run_id = f"int-{uuid.uuid4().hex[:12]}"
    run_json_path: Path | None = None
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
            "data_hash": batch.data_hash,
            "config": {
                "components": [c.to_dict() for c in components],
                "method": method,
                "positions": list(pos_indices),
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": None,
            "evidence_level": "tested",
            "metrics": {
                "clean_metric": clean_mean,
                "corrupted_metric": corrupted_mean,
                "intervened_metric": intervened_mean,
                "recovery": rec,
            },
            "error": None,
        }
        run_json_path = write_run_manifest(run_dir / "run.json", manifest)

    return InterventionOutput(
        run_id=run_id,
        components=list(components),
        method=method,
        clean_metric=clean_mean,
        corrupted_metric=corrupted_mean,
        intervened_metric=intervened_mean,
        recovery=rec,
        per_prompt=per_prompt,
        run_json_path=run_json_path,
    )


@dataclass(frozen=True)
class HeadPatchScore:
    layer: int
    head: int
    intervened_logit_diff: float
    delta_logit_diff: float
    recovery: float


@dataclass
class PatchingScreenResult:
    run_id: str
    clean_metric: float
    corrupted_metric: float
    scores: torch.Tensor  # shape: [n_layers, n_heads]
    recoveries: torch.Tensor  # shape: [n_layers, n_heads]
    ranked_heads: list[HeadPatchScore]
    run_json_path: Path | None


def screen_heads_by_patching(
    loaded: LoadedModel,
    batch: TokenizedBatch,
    positions: PositionsSpec = "last",
    artifacts_dir: Path | None = None,
    behaviour_id: str | None = None,
    seed: int = 42,
) -> PatchingScreenResult:
    """Run real activation patching (clean -> corrupted) on every attention head (layer, head).

    Returns a [n_layers, n_heads] tensor of logit-diff deltas and a ranked head list.
    """
    created_at = utc_now_iso()
    seq_len = int(batch.clean_tokens.shape[1])
    pos_indices = _resolve_positions(positions, seq_len)
    pos_t = torch.tensor(pos_indices, dtype=torch.long, device=loaded.device)  # shape: [n_pos]

    z_hooks = [f"blocks.{layer}.attn.hook_z" for layer in range(loaded.n_layers)]
    z_hook_set = set(z_hooks)

    clean_dev = batch.clean_tokens.to(loaded.device)  # shape: [batch, seq]
    corrupted_dev = batch.corrupted_tokens.to(loaded.device)  # shape: [batch, seq]

    with torch.no_grad():
        clean_logits, clean_cache = loaded.model.run_with_cache(
            clean_dev,
            names_filter=lambda name: name in z_hook_set,
        )  # clean_logits: [batch, seq, vocab]
        corrupted_logits = loaded.model(corrupted_dev)  # shape: [batch, seq, vocab]

        clean_mean = float(
            logit_diff(clean_logits, batch.clean_target_ids, batch.corrupted_target_ids)
            .mean()
            .item()
        )
        corrupted_mean = float(
            logit_diff(corrupted_logits, batch.clean_target_ids, batch.corrupted_target_ids)
            .mean()
            .item()
        )

        scores = torch.zeros((loaded.n_layers, loaded.n_heads), dtype=torch.float32)  # [n_layers, n_heads]
        recoveries = torch.zeros((loaded.n_layers, loaded.n_heads), dtype=torch.float32)  # [n_layers, n_heads]
        entries: list[HeadPatchScore] = []

        for layer in range(loaded.n_layers):
            hook_name = f"blocks.{layer}.attn.hook_z"
            clean_z = clean_cache[hook_name].to(loaded.device)  # shape: [batch, seq, n_heads, d_head]

            for head in range(loaded.n_heads):
                def _patch_head(
                    act: torch.Tensor,
                    hook: object,
                    _src: torch.Tensor = clean_z,
                    _h: int = head,
                ) -> torch.Tensor:
                    # act shape: [batch, seq, n_heads, d_head]
                    assert act.ndim == 4
                    patched = act.clone()
                    patched[:, pos_t, _h, :] = _src[:, pos_t, _h, :]
                    return patched

                patched_logits = loaded.model.run_with_hooks(
                    corrupted_dev,
                    fwd_hooks=[(hook_name, _patch_head)],
                )  # shape: [batch, seq, vocab]
                patched_mean = float(
                    logit_diff(patched_logits, batch.clean_target_ids, batch.corrupted_target_ids)
                    .mean()
                    .item()
                )
                delta = patched_mean - corrupted_mean
                rec = normalized_recovery(patched_mean, corrupted_mean, clean_mean)
                scores[layer, head] = delta
                recoveries[layer, head] = rec
                entries.append(
                    HeadPatchScore(
                        layer=layer,
                        head=head,
                        intervened_logit_diff=patched_mean,
                        delta_logit_diff=delta,
                        recovery=rec,
                    )
                )

    ranked = sorted(entries, key=lambda e: e.delta_logit_diff, reverse=True)
    run_id = f"patch-screen-{uuid.uuid4().hex[:12]}"
    run_json_path: Path | None = None

    if artifacts_dir is not None:
        run_dir = Path(artifacts_dir) / run_id
        manifest = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "behaviour_id": behaviour_id,
            "run_type": "patching",
            "model_id": loaded.spec.id,
            "model_revision": loaded.model_revision,
            "status": "completed",
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "seed": int(seed),
            "versions": collect_versions(),
            "data_hash": batch.data_hash,
            "config": {
                "positions": list(pos_indices),
                "n_layers": loaded.n_layers,
                "n_heads": loaded.n_heads,
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": None,
            "evidence_level": "tested",
            "metrics": {
                "clean_metric": clean_mean,
                "corrupted_metric": corrupted_mean,
                "top_5_heads": [
                    {
                        "head": f"L{e.layer}.H{e.head}",
                        "delta_logit_diff": e.delta_logit_diff,
                        "recovery": e.recovery,
                    }
                    for e in ranked[:5]
                ],
            },
            "error": None,
        }
        run_json_path = write_run_manifest(run_dir / "run.json", manifest)

    return PatchingScreenResult(
        run_id=run_id,
        clean_metric=clean_mean,
        corrupted_metric=corrupted_mean,
        scores=scores,
        recoveries=recoveries,
        ranked_heads=ranked,
        run_json_path=run_json_path,
    )
