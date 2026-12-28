"""Background job executor with live SSE progress publishing."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import defaultdict
from typing import Any

from api import db
from core.attribution import run_attribution_patching, run_direct_logit_attribution
from core.contracts import utc_now_iso
from core.models import load_bridge_model, tokenize_pairs_grouped
from core.patching import ComponentSpec, run_intervention


class RunEventBus:
    """Thread-safe event history + asyncio queue fanout for SSE progress streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = defaultdict(list)

    def publish(self, run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            self._history[run_id].append(event)
            subs = list(self._subscribers.get(run_id, []))
        for loop, q in subs:
            loop.call_soon_threadsafe(q.put_nowait, event)

    def subscribe(self, run_id: str) -> tuple[list[dict[str, Any]], asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            history = list(self._history.get(run_id, []))
            self._subscribers[run_id].append((loop, q))
        return history, q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers[run_id] = [
                (lp, sub_q) for lp, sub_q in self._subscribers.get(run_id, []) if sub_q is not q
            ]


EVENT_BUS = RunEventBus()
_CANCEL_LOCK = threading.Lock()
_CANCEL_EVENTS: dict[str, threading.Event] = {}


def request_cancel(run_id: str) -> None:
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.setdefault(run_id, threading.Event())
        ev.set()


def is_cancelled(run_id: str) -> bool:
    with _CANCEL_LOCK:
        ev = _CANCEL_EVENTS.get(run_id)
        return bool(ev and ev.is_set())


def _mark_cancelled(run_id: str, behaviour: dict[str, Any], run_type: str, config: dict[str, Any], created_at: str) -> None:
    db.upsert_run(
        {
            "run_id": run_id,
            "behaviour_id": behaviour["id"],
            "run_type": run_type,
            "model_id": behaviour["model_id"],
            "status": "cancelled",
            "evidence_level": "observed",
            "config": config,
            "metrics": {},
            "artifact_path": None,
            "data_hash": behaviour["data_hash"],
            "created_at": created_at,
            "completed_at": utc_now_iso(),
            "error": None,
        }
    )
    EVENT_BUS.publish(
        run_id,
        {"run_id": run_id, "step": "Cancelled by user", "done": 0, "total": 1, "status": "cancelled"},
    )


def launch_run_job(
    run_id: str,
    behaviour: dict[str, Any],
    run_type: str,
    seed: int,
    config: dict[str, Any],
) -> None:
    """Spawn a background thread for attribution or patching runs and stream SSE progress."""

    def _worker() -> None:
        with _CANCEL_LOCK:
            _CANCEL_EVENTS.setdefault(run_id, threading.Event())
        tier = str(config.get("tier", "T1"))
        method = str(config.get("method", "atp"))
        pairs = behaviour["pairs_by_tier"].get(tier, [])
        artifacts_dir = db.get_artifacts_dir()
        created_at = utc_now_iso()

        try:
            if is_cancelled(run_id):
                _mark_cancelled(run_id, behaviour, run_type, config, created_at)
                return
            EVENT_BUS.publish(
                run_id,
                {"run_id": run_id, "step": "Loading model", "done": 0, "total": 3, "status": "running"},
            )
            loaded = load_bridge_model(behaviour["model_id"], device="cpu")
            if is_cancelled(run_id):
                _mark_cancelled(run_id, behaviour, run_type, config, created_at)
                return

            if run_type == "attribution":
                EVENT_BUS.publish(
                    run_id,
                    {
                        "run_id": run_id,
                        "step": f"Running {'Attribution Patching' if method == 'atp' else 'Direct Logit Attribution'}",
                        "done": 1,
                        "total": 3,
                        "status": "running",
                    },
                )
                if method == "dla":
                    res = run_direct_logit_attribution(
                        loaded=loaded,
                        pairs=pairs,
                        clean_target=behaviour["clean_target"],
                        corrupted_target=behaviour["corrupted_target"],
                        behaviour_id=behaviour["id"],
                        tier=tier,
                        artifacts_dir=artifacts_dir,
                        seed=seed,
                    )
                else:
                    res = run_attribution_patching(
                        loaded=loaded,
                        pairs=pairs,
                        clean_target=behaviour["clean_target"],
                        corrupted_target=behaviour["corrupted_target"],
                        behaviour_id=behaviour["id"],
                        tier=tier,
                        artifacts_dir=artifacts_dir,
                        seed=seed,
                    )

                metrics = {
                    "method": method,
                    "tier": tier,
                    "head_scores": res.head_scores.tolist(),
                    "mlp_scores": res.mlp_scores.tolist(),
                    "ranked": [
                        {
                            "label": r.component.label(),
                            "layer": r.component.layer,
                            "kind": r.component.kind,
                            "index": r.component.index,
                            "score": r.score,
                        }
                        for r in res.ranked_components
                    ],
                    "core_run_id": res.run_id,
                }
                db.upsert_run(
                    {
                        "run_id": run_id,
                        "behaviour_id": behaviour["id"],
                        "run_type": run_type,
                        "model_id": behaviour["model_id"],
                        "status": "completed",
                        "evidence_level": "observed",
                        "config": {"method": method, "tier": tier, "seed": seed},
                        "metrics": metrics,
                        "artifact_path": str(res.run_json_path.parent) if res.run_json_path else None,
                        "data_hash": behaviour["data_hash"],
                        "created_at": created_at,
                        "completed_at": utc_now_iso(),
                        "error": None,
                    }
                )
                EVENT_BUS.publish(
                    run_id,
                    {"run_id": run_id, "step": "Completed", "done": 3, "total": 3, "status": "completed"},
                )
                return

            if run_type == "patching":
                # Full real activation patching screen over all heads + MLPs
                grouped = tokenize_pairs_grouped(
                    loaded,
                    pairs,
                    default_clean_target=behaviour["clean_target"],
                    default_corrupted_target=behaviour["corrupted_target"],
                )
                total_comps = loaded.n_layers * (loaded.n_heads + 1)
                head_scores = [[0.0 for _ in range(loaded.n_heads)] for _ in range(loaded.n_layers)]
                mlp_scores = [0.0 for _ in range(loaded.n_layers)]
                done = 0

                for layer in range(loaded.n_layers):
                    for head in range(loaded.n_heads):
                        if is_cancelled(run_id):
                            _mark_cancelled(run_id, behaviour, run_type, config, created_at)
                            return
                        comp = ComponentSpec(layer=layer, kind="head", index=head)
                        delta_sum = 0.0
                        for _, sub_batch in grouped.groups:
                            out = run_intervention(loaded, sub_batch, [comp], method="patch", positions="all", seed=seed)
                            delta_sum += (out.intervened_metric - out.corrupted_metric) * int(sub_batch.clean_tokens.shape[0])
                        head_scores[layer][head] = delta_sum / float(grouped.total_pairs)
                        done += 1
                        if done % 6 == 0 or done == total_comps:
                            EVENT_BUS.publish(
                                run_id,
                                {
                                    "run_id": run_id,
                                    "step": f"Patching {comp.label()}",
                                    "done": done,
                                    "total": total_comps,
                                    "status": "running",
                                },
                            )

                    mlp_comp = ComponentSpec(layer=layer, kind="mlp")
                    delta_sum = 0.0
                    for _, sub_batch in grouped.groups:
                        out = run_intervention(loaded, sub_batch, [mlp_comp], method="patch", positions="all", seed=seed)
                        delta_sum += (out.intervened_metric - out.corrupted_metric) * int(sub_batch.clean_tokens.shape[0])
                    mlp_scores[layer] = delta_sum / float(grouped.total_pairs)
                    done += 1

                ranked: list[dict[str, Any]] = []
                for l in range(loaded.n_layers):
                    for h in range(loaded.n_heads):
                        ranked.append({"label": f"L{l}.H{h}", "layer": l, "kind": "head", "index": h, "score": head_scores[l][h]})
                    ranked.append({"label": f"L{l}.MLP", "layer": l, "kind": "mlp", "index": None, "score": mlp_scores[l]})
                ranked.sort(key=lambda r: abs(float(r["score"])), reverse=True)

                db.upsert_run(
                    {
                        "run_id": run_id,
                        "behaviour_id": behaviour["id"],
                        "run_type": "patching",
                        "model_id": behaviour["model_id"],
                        "status": "completed",
                        "evidence_level": "tested",
                        "config": {"method": "patch", "tier": tier, "seed": seed},
                        "metrics": {
                            "method": "patch",
                            "tier": tier,
                            "head_scores": head_scores,
                            "mlp_scores": mlp_scores,
                            "ranked": ranked,
                        },
                        "artifact_path": None,
                        "data_hash": behaviour["data_hash"],
                        "created_at": created_at,
                        "completed_at": utc_now_iso(),
                        "error": None,
                    }
                )
                EVENT_BUS.publish(
                    run_id,
                    {"run_id": run_id, "step": "Completed", "done": total_comps, "total": total_comps, "status": "completed"},
                )
                return

            raise ValueError(f"Unsupported background run_type: {run_type}")
        except Exception as exc:
            db.upsert_run(
                {
                    "run_id": run_id,
                    "behaviour_id": behaviour["id"],
                    "run_type": run_type,
                    "model_id": behaviour["model_id"],
                    "status": "failed",
                    "evidence_level": "observed",
                    "config": config,
                    "metrics": {},
                    "artifact_path": None,
                    "data_hash": behaviour["data_hash"],
                    "created_at": created_at,
                    "completed_at": utc_now_iso(),
                    "error": str(exc),
                }
            )
            EVENT_BUS.publish(
                run_id,
                {"run_id": run_id, "step": "Failed", "done": 0, "total": 1, "status": "failed", "error": str(exc)},
            )

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
