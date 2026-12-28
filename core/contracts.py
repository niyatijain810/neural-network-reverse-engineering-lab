"""Frozen contract loaders, manifest validation, versioning, and deterministic hashing."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_DIR = REPO_ROOT / "contracts"
THRESHOLDS_PATH = CONTRACTS_DIR / "thresholds.json"
RUN_SCHEMA_PATH = CONTRACTS_DIR / "run.schema.json"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    hf_name: str
    bridge_name: str
    architecture: str
    n_layers: int
    n_heads: int
    d_model: int
    d_head: int
    d_mlp: int
    parallel_attn_mlp: bool
    pretrained_sae_release: str | None = None


def _load_thresholds_raw() -> dict[str, Any]:
    return json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))


def list_allowlisted_models() -> list[ModelSpec]:
    raw = _load_thresholds_raw()
    return [ModelSpec(**item) for item in raw["allowlisted_models"]]


def get_model_spec(model_id: str) -> ModelSpec:
    for spec in list_allowlisted_models():
        if spec.id == model_id:
            return spec
    allowed = [m.id for m in list_allowlisted_models()]
    raise ValueError(f"Model '{model_id}' is not in the allow list: {allowed}")


def get_gate_0_threshold() -> float:
    return float(_load_thresholds_raw()["gate_0"]["min_correct_sign_fraction"])


def get_verification_thresholds() -> dict[str, Any]:
    return dict(_load_thresholds_raw()["verification_bar"])


def compute_data_hash(payload: Any) -> str:
    """Deterministic SHA-256 hash over canonical JSON representation of input data."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def collect_versions() -> dict[str, str]:
    """Collect exact runtime and library versions for run.json provenance."""
    return {
        "python": platform.python_version(),
        "torch": _pkg_version("torch"),
        "transformers": _pkg_version("transformers"),
        "transformer_lens": _pkg_version("transformer-lens"),
        "sae_lens": _pkg_version("sae-lens"),
        "safetensors": _pkg_version("safetensors"),
    }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_run_manifest(manifest: dict[str, Any]) -> None:
    """Validate a run.json dictionary against the frozen contracts/run.schema.json."""
    schema = json.loads(RUN_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    """Validate and atomically write run.json."""
    validate_run_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
