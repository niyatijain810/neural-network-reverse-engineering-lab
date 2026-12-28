"""Pydantic request/response schemas aligned with contracts/api.schema.json."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

EvidenceLevel = Literal["observed", "tested", "verified"]


class ModelSpecOut(BaseModel):
    id: str
    display_name: str
    hf_name: str
    architecture: Literal["sequential", "parallel"]
    n_layers: int
    n_heads: int
    d_model: int
    d_head: int
    d_mlp: int
    parallel_attn_mlp: bool
    pretrained_sae_release: str | None = None


class PromptPairIn(BaseModel):
    id: str | None = None
    clean: str
    corrupted: str
    clean_target: str | None = None
    corrupted_target: str | None = None


class BehaviourCreateIn(BaseModel):
    name: str = Field(..., min_length=1)
    model_id: str
    pairs_by_tier: dict[str, list[PromptPairIn]]
    clean_target: str
    corrupted_target: str
    metric: Literal["logit_diff"] = "logit_diff"


class BehaviourOut(BaseModel):
    id: str
    name: str
    model_id: str
    pairs_by_tier: dict[str, list[dict[str, Any]]]
    clean_target: str
    corrupted_target: str
    metric: str
    data_hash: str
    created_at: str


class GateResultOut(BaseModel):
    run_id: str
    behaviour_id: str
    tier: str
    passed: bool
    correct_sign_count: int
    total_pairs: int
    correct_sign_fraction: float
    mean_logit_diff: float
    mean_clean_logit_diff: float
    mean_corrupted_logit_diff: float
    per_prompt: list[dict[str, Any]]
    evidence_level: EvidenceLevel


class ComponentIn(BaseModel):
    layer: int = Field(..., ge=0)
    kind: Literal["head", "mlp", "resid_pre", "resid_post", "sae_feature"]
    index: int | None = Field(default=None, ge=0)


class RunCreateIn(BaseModel):
    behaviour_id: str
    run_type: Literal["attribution", "patching", "path_patching", "verification"]
    seed: int = 42
    config: dict[str, Any] = Field(default_factory=dict)


class RunRecordOut(BaseModel):
    run_id: str
    behaviour_id: str | None
    run_type: str
    model_id: str
    status: str
    evidence_level: EvidenceLevel
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifact_path: str | None = None
    data_hash: str
    stale: bool = False
    created_at: str
    completed_at: str | None = None
    error: str | None = None


class InterventionRequestIn(BaseModel):
    behaviour_id: str
    components: list[ComponentIn] = Field(..., min_length=1)
    method: Literal["patch", "resample", "zero"] = "patch"
    positions: Literal["all", "last"] | list[int] = "all"
    tier: str = "T1"
    seed: int = 42
    n_random_baseline: int = Field(default=12, ge=0, le=100)


class InterventionResultOut(BaseModel):
    run_id: str
    components: list[ComponentIn]
    method: str
    clean_metric: float
    corrupted_metric: float
    intervened_metric: float
    recovery: float
    random_baseline_p95: float | None
    per_prompt: list[dict[str, Any]]
    evidence_level: EvidenceLevel


class EdgeIn(BaseModel):
    source: ComponentIn
    target: ComponentIn
    effect: float | None = None


class CircuitCreateIn(BaseModel):
    behaviour_id: str
    name: str = Field(..., min_length=1)
    components: list[ComponentIn] = Field(..., min_length=1)
    edges: list[EdgeIn] = Field(default_factory=list)


class CircuitOut(BaseModel):
    id: str
    behaviour_id: str
    name: str
    components: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    evidence_level: EvidenceLevel
    verification: dict[str, Any] | None = None
    created_at: str
