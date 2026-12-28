"""Activation extraction and content-addressed safetensors caching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file, save_file

from core.contracts import (
    collect_versions,
    compute_data_hash,
    utc_now_iso,
    validate_run_manifest,
    write_run_manifest,
)
from core.models import LoadedModel


def default_core_hook_names(n_layers: int) -> list[str]:
    """Canonical hook points cached for patching and attribution."""
    names: list[str] = []
    for layer in range(n_layers):
        names.extend(
            [
                f"blocks.{layer}.hook_resid_pre",
                f"blocks.{layer}.hook_resid_post",
                f"blocks.{layer}.attn.hook_z",
                f"blocks.{layer}.hook_mlp_out",
            ]
        )
    return names


@dataclass
class ActivationCacheResult:
    run_id: str
    tensors: dict[str, torch.Tensor]
    reused_cache: bool
    run_json_path: Path
    tensors_path: Path


def extract_and_cache(
    loaded: LoadedModel,
    tokens: torch.Tensor,
    cache_key: str,
    artifacts_dir: Path,
    hook_names: Iterable[str] | None = None,
    data_hash: str | None = None,
    behaviour_id: str | None = None,
    seed: int = 42,
) -> ActivationCacheResult:
    """Extract activations via TransformerBridge.run_with_cache and cache to safetensors.

    Re-running with the same cache_key, model_id, data_hash, and hook_names reuses the cache.

    Shapes:
        tokens: [batch, seq]
    """
    assert tokens.ndim == 2, f"Expected tokens [batch, seq], got {tuple(tokens.shape)}"
    selected_hooks = (
        sorted(set(hook_names))
        if hook_names is not None
        else default_core_hook_names(loaded.n_layers)
    )
    resolved_hash = data_hash or compute_data_hash(tokens.tolist())
    run_dir = Path(artifacts_dir) / cache_key
    run_json_path = run_dir / "run.json"
    tensors_path = run_dir / "tensors.safetensors"

    if run_json_path.exists() and tensors_path.exists():
        existing = json.loads(run_json_path.read_text(encoding="utf-8"))
        validate_run_manifest(existing)
        same_manifest = (
            existing.get("status") == "completed"
            and existing.get("model_id") == loaded.spec.id
            and existing.get("data_hash") == resolved_hash
            and existing.get("config", {}).get("hook_names") == selected_hooks
        )
        if same_manifest:
            cached_tensors = load_file(str(tensors_path), device="cpu")
            return ActivationCacheResult(
                run_id=str(existing["run_id"]),
                tensors=cached_tensors,
                reused_cache=True,
                run_json_path=run_json_path,
                tensors_path=tensors_path,
            )

    torch.manual_seed(seed)
    created_at = utc_now_iso()
    hook_set = set(selected_hooks)
    tokens_dev = tokens.to(loaded.device)  # shape: [batch, seq]

    with torch.no_grad():
        _, cache = loaded.model.run_with_cache(
            tokens_dev,
            names_filter=lambda name: name in hook_set,
        )

    tensors: dict[str, torch.Tensor] = {}
    for name in selected_hooks:
        t = cache[name].detach().to("cpu").contiguous().clone()
        tensors[name] = t

    run_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(tensors_path))

    run_id = f"cache-{cache_key}"
    manifest = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "behaviour_id": behaviour_id,
        "run_type": "cache",
        "model_id": loaded.spec.id,
        "model_revision": loaded.model_revision,
        "status": "completed",
        "created_at": created_at,
        "completed_at": utc_now_iso(),
        "seed": int(seed),
        "versions": collect_versions(),
        "data_hash": resolved_hash,
        "config": {
            "cache_key": cache_key,
            "hook_names": selected_hooks,
            "batch_size": int(tokens.shape[0]),
            "seq_len": int(tokens.shape[1]),
        },
        "artifact_path": str(run_dir),
        "tensors_file": tensors_path.name,
        "results_file": None,
        "evidence_level": "observed",
        "metrics": {
            "n_cached_hooks": len(tensors),
        },
        "error": None,
    }
    write_run_manifest(run_json_path, manifest)

    return ActivationCacheResult(
        run_id=run_id,
        tensors=tensors,
        reused_cache=False,
        run_json_path=run_json_path,
        tensors_path=tensors_path,
    )
