"""FastAPI application implementing contracts/api.schema.json."""

from __future__ import annotations

import json
import os
import random
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from sse_starlette.sse import EventSourceResponse

from api import db
from api.jobs import EVENT_BUS, launch_run_job, request_cancel
from api.schemas import (
    BehaviourCreateIn,
    BehaviourOut,
    CircuitCreateIn,
    CircuitOut,
    ComponentIn,
    GateResultOut,
    InterventionRequestIn,
    InterventionResultOut,
    ModelSpecOut,
    RunCreateIn,
    RunRecordOut,
)
from core.attribution import run_gate_0
from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.contracts import compute_data_hash, list_allowlisted_models, utc_now_iso
from core.models import (
    TokenLengthMismatchError,
    load_bridge_model,
    tokenize_pairs_grouped,
    validate_prompt_pair_lengths,
)
from core.patching import ComponentSpec, run_intervention
from core.sae import (
    get_feature_detail,
    inspect_layer_features,
    list_available_saes,
    steer_sae_feature,
)
from core.search import run_circuit_threshold_sweep
from core.verification import (
    render_circuit_report_markdown,
    trace_circuit_edges,
    verify_circuit,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(
    title="Neural Network Reverse Engineering Lab API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/colab/status")
def colab_status() -> dict[str, Any]:
    """Detect whether Colab runtime or Drive artifact sync directory is connected."""
    sync_dir = os.environ.get("COLAB_SYNC_DIR")
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG"))
    sync_exists = bool(sync_dir and db.Path(sync_dir).exists())
    connected = in_colab or sync_exists
    scripts_dir = db.REPO_ROOT / "colab"
    scripts = sorted(p.name for p in scripts_dir.glob("*.py")) if scripts_dir.exists() else []
    return {
        "connected": connected,
        "message": (
            f"Colab sync connected ({sync_dir})."
            if connected
            else "Colab is disconnected. Local analysis still works."
        ),
        "sync_dir": sync_dir,
        "scripts": scripts,
    }


@app.post("/behaviours/{behaviour_id}/circuit-search")
def search_circuit_for_behaviour(
    behaviour_id: str,
    seed: int = 42,
    prune_for_minimality: bool = True,
) -> dict[str, Any]:
    """F10: Run automatic circuit search by AtP threshold sweep and return faithfulness-vs-size curve."""
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")

    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    result = run_circuit_threshold_sweep(
        loaded=loaded,
        behaviour_id=behaviour_id,
        pairs_by_tier=behaviour["pairs_by_tier"],
        clean_target=behaviour["clean_target"],
        corrupted_target=behaviour["corrupted_target"],
        data_hash=behaviour["data_hash"],
        artifacts_dir=db.get_artifacts_dir(),
        seed=seed,
        prune_for_minimality=prune_for_minimality,
    )
    return result


@app.get("/models", response_model=list[ModelSpecOut])
def get_models() -> list[ModelSpecOut]:
    return [ModelSpecOut(**m.__dict__) for m in list_allowlisted_models()]


@app.get("/behaviours/presets")
def get_behaviour_presets() -> list[dict[str, Any]]:
    b = python_vs_js_punctuation_bpe_behaviour()
    return [
        {
            "id": b.id,
            "name": b.name,
            "model_id": "pythia-70m-deduped",
            "clean_target": b.clean_target,
            "corrupted_target": b.corrupted_target,
            "metric": b.metric,
            "pairs_by_tier": b.pairs_by_tier,
        }
    ]


@app.get("/behaviours", response_model=list[BehaviourOut])
def list_behaviours() -> list[BehaviourOut]:
    return [BehaviourOut(**b) for b in db.list_behaviours()]


@app.post("/behaviours", response_model=BehaviourOut, status_code=201)
def create_behaviour(payload: BehaviourCreateIn) -> BehaviourOut:
    try:
        loaded = load_bridge_model(payload.model_id, device="cpu")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pairs_by_tier: dict[str, list[dict[str, Any]]] = {}
    for tier, pairs in payload.pairs_by_tier.items():
        if not pairs:
            pairs_by_tier[tier] = []
            continue
        raw_pairs = [
            {
                "id": p.id or f"{tier.lower()}-{i + 1:02d}",
                "clean": p.clean,
                "corrupted": p.corrupted,
            }
            for i, p in enumerate(pairs)
        ]
        try:
            validate_prompt_pair_lengths(loaded.tokenizer, raw_pairs)
        except TokenLengthMismatchError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": str(exc),
                    "tier": tier,
                    "pair_id": exc.pair_id,
                    "clean": exc.clean_text,
                    "corrupted": exc.corrupted_text,
                    "clean_len": exc.clean_len,
                    "corrupted_len": exc.corrupted_len,
                },
            ) from exc
        pairs_by_tier[tier] = raw_pairs

    if not pairs_by_tier.get("T1"):
        raise HTTPException(status_code=422, detail="At least one T1 prompt pair is required.")

    # Validate targets are single tokens
    for label, tok_str in (("clean_target", payload.clean_target), ("corrupted_target", payload.corrupted_target)):
        ids = loaded.tokenizer.encode(tok_str, add_special_tokens=False)
        if len(ids) != 1:
            raise HTTPException(
                status_code=422,
                detail=f"{label} {tok_str!r} must encode to exactly 1 token (got {len(ids)}).",
            )

    behaviour_id = f"beh-{uuid.uuid4().hex[:10]}"
    data_hash = compute_data_hash(
        {
            "model_id": payload.model_id,
            "clean_target": payload.clean_target,
            "corrupted_target": payload.corrupted_target,
            "pairs_by_tier": pairs_by_tier,
        }
    )
    record = {
        "id": behaviour_id,
        "name": payload.name,
        "model_id": payload.model_id,
        "pairs_by_tier": pairs_by_tier,
        "clean_target": payload.clean_target,
        "corrupted_target": payload.corrupted_target,
        "metric": payload.metric,
        "data_hash": data_hash,
        "created_at": utc_now_iso(),
    }
    db.save_behaviour(record)
    return BehaviourOut(**record)


@app.post("/behaviours/{behaviour_id}/gate", response_model=GateResultOut)
def run_behaviour_gate(behaviour_id: str, tier: str = "T1", seed: int = 42) -> GateResultOut:
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    pairs = behaviour["pairs_by_tier"].get(tier, [])
    if not pairs:
        raise HTTPException(status_code=422, detail=f"No prompt pairs in tier '{tier}'.")

    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    res = run_gate_0(
        loaded=loaded,
        pairs=pairs,
        clean_target=behaviour["clean_target"],
        corrupted_target=behaviour["corrupted_target"],
        behaviour_id=behaviour_id,
        tier=tier,
        artifacts_dir=db.get_artifacts_dir(),
        seed=seed,
    )
    s = res.summary
    metrics = {
        "tier": tier,
        "passed": s.passed,
        "correct_sign_count": s.correct_sign_count,
        "total_pairs": s.total_pairs,
        "correct_sign_fraction": s.correct_sign_fraction,
        "mean_clean_logit_diff": s.mean_clean_logit_diff,
        "mean_corrupted_logit_diff": s.mean_corrupted_logit_diff,
        "per_prompt": s.per_prompt,
    }
    now = utc_now_iso()
    db.upsert_run(
        {
            "run_id": res.run_id,
            "behaviour_id": behaviour_id,
            "run_type": "gate",
            "model_id": behaviour["model_id"],
            "status": "completed",
            "evidence_level": "observed",
            "config": {"tier": tier, "seed": seed},
            "metrics": metrics,
            "artifact_path": str(res.run_json_path.parent) if res.run_json_path else None,
            "data_hash": behaviour["data_hash"],
            "created_at": now,
            "completed_at": now,
            "error": None,
        }
    )
    return GateResultOut(
        run_id=res.run_id,
        behaviour_id=behaviour_id,
        tier=tier,
        passed=s.passed,
        correct_sign_count=s.correct_sign_count,
        total_pairs=s.total_pairs,
        correct_sign_fraction=s.correct_sign_fraction,
        mean_logit_diff=s.mean_clean_logit_diff,
        mean_clean_logit_diff=s.mean_clean_logit_diff,
        mean_corrupted_logit_diff=s.mean_corrupted_logit_diff,
        per_prompt=s.per_prompt,
        evidence_level="observed",
    )


@app.get("/behaviours/{behaviour_id}/runs", response_model=list[RunRecordOut])
def get_behaviour_runs(behaviour_id: str) -> list[RunRecordOut]:
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    runs = db.list_runs_for_behaviour(behaviour_id)
    return [
        RunRecordOut(**r, stale=(r["data_hash"] != behaviour["data_hash"]))
        for r in runs
    ]


@app.post("/runs", response_model=RunRecordOut, status_code=202)
def start_run(payload: RunCreateIn) -> RunRecordOut:
    behaviour = db.get_behaviour(payload.behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{payload.behaviour_id}' not found.")

    run_id = f"run-{payload.run_type}-{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()
    record = {
        "run_id": run_id,
        "behaviour_id": payload.behaviour_id,
        "run_type": payload.run_type,
        "model_id": behaviour["model_id"],
        "status": "running",
        "evidence_level": "tested" if payload.run_type == "patching" else "observed",
        "config": payload.config,
        "metrics": {},
        "artifact_path": None,
        "data_hash": behaviour["data_hash"],
        "created_at": now,
        "completed_at": None,
        "error": None,
    }
    db.upsert_run(record)
    launch_run_job(run_id, behaviour, payload.run_type, payload.seed, payload.config)
    return RunRecordOut(**record, stale=False)


@app.get("/runs/{run_id}", response_model=RunRecordOut)
def get_run(run_id: str) -> RunRecordOut:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    behaviour = db.get_behaviour(run["behaviour_id"]) if run["behaviour_id"] else None
    stale = bool(behaviour and run["data_hash"] != behaviour["data_hash"])
    return RunRecordOut(**run, stale=stale)


@app.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str) -> dict[str, str]:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    request_cancel(run_id)
    if run["status"] in ("queued", "running"):
        run["status"] = "cancelled"
        run["completed_at"] = utc_now_iso()
        db.upsert_run(run)
        EVENT_BUS.publish(
            run_id,
            {"run_id": run_id, "step": "Cancelled by user", "done": 0, "total": 1, "status": "cancelled"},
        )
    return {"run_id": run_id, "status": run["status"]}


@app.get("/runs/{run_id}/events")
async def stream_run_events(run_id: str) -> EventSourceResponse:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    async def _event_gen() -> AsyncIterator[dict[str, str]]:
        history, q = EVENT_BUS.subscribe(run_id)
        try:
            for item in history:
                yield {"event": "progress", "data": json.dumps(item)}
                if item.get("status") in ("completed", "failed", "cancelled"):
                    return
            # If already finished in DB before subscribing
            current = db.get_run(run_id)
            if current and current["status"] in ("completed", "failed", "cancelled"):
                yield {
                    "event": "progress",
                    "data": json.dumps({"run_id": run_id, "status": current["status"], "done": 1, "total": 1}),
                }
                return
            while True:
                item = await q.get()
                yield {"event": "progress", "data": json.dumps(item)}
                if item.get("status") in ("completed", "failed", "cancelled"):
                    return
        finally:
            EVENT_BUS.unsubscribe(run_id, q)

    return EventSourceResponse(_event_gen())


@app.get("/behaviours/{behaviour_id}/attention/{layer}/{head}")
def get_head_attention_pattern(
    behaviour_id: str,
    layer: int,
    head: int,
    tier: str = "T1",
    pair_index: int = 0,
) -> dict[str, Any]:
    """Return real token-by-token attention pattern for a head on a clean prompt."""
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    pairs = behaviour["pairs_by_tier"].get(tier, [])
    if not pairs or pair_index < 0 or pair_index >= len(pairs):
        raise HTTPException(status_code=422, detail="Invalid tier or pair_index.")

    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    if layer < 0 or layer >= loaded.n_layers or head < 0 or head >= loaded.n_heads:
        raise HTTPException(status_code=422, detail="Layer or head out of range.")

    prompt = pairs[pair_index]["clean"]
    toks = loaded.tokenizer(prompt, return_tensors="pt")["input_ids"]  # shape: [1, seq]
    hook_name = f"blocks.{layer}.attn.hook_pattern"
    with torch.no_grad():
        _, cache = loaded.model.run_with_cache(
            toks.to(loaded.device),
            names_filter=lambda n: n == hook_name,
        )
    pattern = cache[hook_name][0, head].detach().to("cpu")  # shape: [seq, seq]
    str_tokens = [loaded.tokenizer.decode([tid]) for tid in toks[0].tolist()]
    return {
        "layer": layer,
        "head": head,
        "prompt": prompt,
        "tokens": str_tokens,
        "pattern": pattern.tolist(),
        "evidence_level": "observed",
    }


@app.post("/interventions", response_model=InterventionResultOut)
def run_live_intervention(payload: InterventionRequestIn) -> InterventionResultOut:
    behaviour = db.get_behaviour(payload.behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{payload.behaviour_id}' not found.")
    pairs = behaviour["pairs_by_tier"].get(payload.tier, [])
    if not pairs:
        raise HTTPException(status_code=422, detail=f"No pairs in tier '{payload.tier}'.")

    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    comps = [
        ComponentSpec(layer=c.layer, kind=c.kind, index=c.index)  # type: ignore[arg-type]
        for c in payload.components
    ]
    grouped = tokenize_pairs_grouped(
        loaded,
        pairs,
        default_clean_target=behaviour["clean_target"],
        default_corrupted_target=behaviour["corrupted_target"],
    )

    clean_sum = 0.0
    corr_sum = 0.0
    int_sum = 0.0
    per_prompt: list[dict[str, Any]] = [{} for _ in range(grouped.total_pairs)]

    for indices, sub_batch in grouped.groups:
        n = int(sub_batch.clean_tokens.shape[0])
        out = run_intervention(
            loaded=loaded,
            batch=sub_batch,
            components=comps,
            method=payload.method,
            positions=payload.positions,
            artifacts_dir=None,
            seed=payload.seed,
        )
        clean_sum += out.clean_metric * n
        corr_sum += out.corrupted_metric * n
        int_sum += out.intervened_metric * n
        for local_i, global_i in enumerate(indices):
            row = dict(out.per_prompt[local_i])
            row["clean_prompt"] = pairs[global_i]["clean"]
            row["corrupted_prompt"] = pairs[global_i]["corrupted"]
            per_prompt[global_i] = row

    n_all = float(grouped.total_pairs)
    clean_mean = clean_sum / n_all
    corr_mean = corr_sum / n_all
    int_mean = int_sum / n_all
    denom = clean_mean - corr_mean
    recovery = (int_mean - corr_mean) / denom if abs(denom) > 1e-8 else 0.0

    # Random baseline of the same component set size
    random_p95: float | None = None
    if payload.n_random_baseline > 0:
        all_pool: list[ComponentSpec] = []
        for l in range(loaded.n_layers):
            for h in range(loaded.n_heads):
                all_pool.append(ComponentSpec(layer=l, kind="head", index=h))
            all_pool.append(ComponentSpec(layer=l, kind="mlp"))
        rng = random.Random(payload.seed)
        k = min(len(comps), len(all_pool))
        sample_metrics: list[float] = []
        for s_idx in range(payload.n_random_baseline):
            sample_comps = rng.sample(all_pool, k)
            s_sum = 0.0
            for _, sub_batch in grouped.groups:
                n = int(sub_batch.clean_tokens.shape[0])
                s_out = run_intervention(
                    loaded=loaded,
                    batch=sub_batch,
                    components=sample_comps,
                    method=payload.method,
                    positions=payload.positions,
                    artifacts_dir=None,
                    seed=payload.seed + s_idx + 1,
                )
                s_sum += s_out.intervened_metric * n
            sample_metrics.append(s_sum / n_all)
        random_p95 = float(np.percentile(sample_metrics, 95.0))

    run_id = f"int-{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()
    db.upsert_run(
        {
            "run_id": run_id,
            "behaviour_id": payload.behaviour_id,
            "run_type": "intervention",
            "model_id": behaviour["model_id"],
            "status": "completed",
            "evidence_level": "tested",
            "config": {
                "components": [c.model_dump() for c in payload.components],
                "method": payload.method,
                "positions": payload.positions,
                "tier": payload.tier,
                "seed": payload.seed,
            },
            "metrics": {
                "clean_metric": clean_mean,
                "corrupted_metric": corr_mean,
                "intervened_metric": int_mean,
                "recovery": recovery,
                "random_baseline_p95": random_p95,
            },
            "artifact_path": None,
            "data_hash": behaviour["data_hash"],
            "created_at": now,
            "completed_at": now,
            "error": None,
        }
    )

    return InterventionResultOut(
        run_id=run_id,
        components=payload.components,
        method=payload.method,
        clean_metric=clean_mean,
        corrupted_metric=corr_mean,
        intervened_metric=int_mean,
        recovery=recovery,
        random_baseline_p95=random_p95,
        per_prompt=per_prompt,
        evidence_level="tested",
    )


@app.get("/behaviours/{behaviour_id}/circuits", response_model=list[CircuitOut])
def list_circuits(behaviour_id: str) -> list[CircuitOut]:
    return [CircuitOut(**c) for c in db.list_circuits_for_behaviour(behaviour_id)]


@app.post("/circuits", response_model=CircuitOut, status_code=201)
def create_circuit(payload: CircuitCreateIn) -> CircuitOut:
    behaviour = db.get_behaviour(payload.behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{payload.behaviour_id}' not found.")
    circuit_id = f"cir-{uuid.uuid4().hex[:10]}"
    record = {
        "id": circuit_id,
        "behaviour_id": payload.behaviour_id,
        "name": payload.name,
        "components": [c.model_dump() for c in payload.components],
        "edges": [e.model_dump() for e in payload.edges],
        "evidence_level": "observed",
        "verification": None,
        "created_at": utc_now_iso(),
    }
    db.save_circuit(record)
    return CircuitOut(**record)


@app.post("/circuits/{circuit_id}/trace", response_model=CircuitOut)
def trace_circuit(circuit_id: str, tier: str = "T1") -> CircuitOut:
    circuit = db.get_circuit(circuit_id)
    if circuit is None:
        raise HTTPException(status_code=404, detail=f"Circuit '{circuit_id}' not found.")
    behaviour = db.get_behaviour(circuit["behaviour_id"])
    if behaviour is None:
        raise HTTPException(status_code=404, detail="Parent behaviour not found.")
    pairs = behaviour["pairs_by_tier"].get(tier, [])
    if not pairs:
        raise HTTPException(status_code=422, detail=f"No pairs in tier '{tier}'.")

    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    comps = [
        ComponentSpec(layer=c["layer"], kind=c["kind"], index=c.get("index"))
        for c in circuit["components"]
    ]
    traced = trace_circuit_edges(
        loaded=loaded,
        pairs=pairs,
        clean_target=behaviour["clean_target"],
        corrupted_target=behaviour["corrupted_target"],
        components=comps,
    )
    circuit["edges"] = [
        {"source": e["source"], "target": e["target"], "effect": e["effect"]} for e in traced
    ]
    if circuit["evidence_level"] == "observed":
        circuit["evidence_level"] = "tested"
    db.save_circuit(circuit)
    return CircuitOut(**circuit)


@app.post("/circuits/{circuit_id}/verify")
def verify_circuit_endpoint(circuit_id: str, seed: int = 42) -> dict[str, Any]:
    circuit = db.get_circuit(circuit_id)
    if circuit is None:
        raise HTTPException(status_code=404, detail=f"Circuit '{circuit_id}' not found.")
    behaviour = db.get_behaviour(circuit["behaviour_id"])
    if behaviour is None:
        raise HTTPException(status_code=404, detail="Parent behaviour not found.")

    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    comps = [
        ComponentSpec(layer=c["layer"], kind=c["kind"], index=c.get("index"))
        for c in circuit["components"]
    ]
    try:
        out = verify_circuit(
            loaded=loaded,
            behaviour_id=behaviour["id"],
            pairs_by_tier=behaviour["pairs_by_tier"],
            clean_target=behaviour["clean_target"],
            corrupted_target=behaviour["corrupted_target"],
            circuit_id=circuit_id,
            components=comps,
            data_hash=behaviour["data_hash"],
            artifacts_dir=db.get_artifacts_dir(),
            seed=seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    now = utc_now_iso()
    db.upsert_run(
        {
            "run_id": out.run_id,
            "behaviour_id": behaviour["id"],
            "run_type": "verification",
            "model_id": behaviour["model_id"],
            "status": "completed",
            "evidence_level": out.evidence_level,
            "config": {"circuit_id": circuit_id, "seed": seed},
            "metrics": out.report,
            "artifact_path": str(out.run_json_path.parent) if out.run_json_path else None,
            "data_hash": behaviour["data_hash"],
            "created_at": now,
            "completed_at": now,
            "error": None,
        }
    )

    circuit["evidence_level"] = out.evidence_level
    circuit["verification"] = out.report
    db.save_circuit(circuit)
    return out.report


@app.get("/circuits/{circuit_id}/report", response_class=PlainTextResponse)
def export_circuit_report(circuit_id: str) -> str:
    circuit = db.get_circuit(circuit_id)
    if circuit is None:
        raise HTTPException(status_code=404, detail=f"Circuit '{circuit_id}' not found.")
    behaviour = db.get_behaviour(circuit["behaviour_id"])
    if behaviour is None:
        raise HTTPException(status_code=404, detail="Parent behaviour not found.")

    verification = circuit.get("verification")
    manifest: dict[str, Any] | None = None
    if verification and verification.get("run_id"):
        run_rec = db.get_run(str(verification["run_id"]))
        if run_rec and run_rec.get("artifact_path"):
            run_json = db.Path(run_rec["artifact_path"]) / "run.json"
            if run_json.exists():
                manifest = json.loads(run_json.read_text(encoding="utf-8"))

    return render_circuit_report_markdown(
        behaviour=behaviour,
        circuit=circuit,
        verification=verification,
        manifest=manifest,
    )


@app.get("/behaviours/{behaviour_id}/sae/layers")
def get_behaviour_sae_layers(behaviour_id: str) -> list[dict[str, Any]]:
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    return list_available_saes(behaviour["model_id"])


@app.get("/behaviours/{behaviour_id}/sae/{layer}")
def inspect_behaviour_sae_layer(
    behaviour_id: str,
    layer: int,
    tier: str = "T1",
    top_k: int = 24,
) -> dict[str, Any]:
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    pairs = behaviour["pairs_by_tier"].get(tier, [])
    if not pairs:
        raise HTTPException(status_code=422, detail=f"No pairs in tier '{tier}'.")
    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    try:
        return inspect_layer_features(
            loaded=loaded,
            layer=layer,
            pairs=pairs,
            behaviour_id=behaviour_id,
            top_k=top_k,
            artifacts_dir=db.get_artifacts_dir(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/features/{layer}/{index}")
def get_sae_feature_detail(
    layer: int,
    index: int,
    behaviour_id: str,
    tier: str = "T1",
) -> dict[str, Any]:
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    pairs = behaviour["pairs_by_tier"].get(tier, [])
    if not pairs:
        raise HTTPException(status_code=422, detail=f"No pairs in tier '{tier}'.")
    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    try:
        return get_feature_detail(loaded=loaded, layer=layer, index=index, pairs=pairs)
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/features/{layer}/{index}/steer")
def steer_sae_feature_endpoint(
    layer: int,
    index: int,
    behaviour_id: str,
    scale: float = 0.0,
    tier: str = "T1",
) -> dict[str, Any]:
    behaviour = db.get_behaviour(behaviour_id)
    if behaviour is None:
        raise HTTPException(status_code=404, detail=f"Behaviour '{behaviour_id}' not found.")
    pairs = behaviour["pairs_by_tier"].get(tier, [])
    if not pairs:
        raise HTTPException(status_code=422, detail=f"No pairs in tier '{tier}'.")
    loaded = load_bridge_model(behaviour["model_id"], device="cpu")
    try:
        return steer_sae_feature(
            loaded=loaded,
            layer=layer,
            index=index,
            pairs=pairs,
            clean_target=behaviour["clean_target"],
            corrupted_target=behaviour["corrupted_target"],
            scale=scale,
            behaviour_id=behaviour_id,
            artifacts_dir=db.get_artifacts_dir(),
        )
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
