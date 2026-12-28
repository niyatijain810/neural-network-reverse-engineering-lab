"""F8 reproducibility verifier: replay an experimental run strictly from its saved run.json manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.attribution import (
    run_attribution_patching,
    run_direct_logit_attribution,
    run_gate_0,
)
from core.contracts import compute_data_hash, validate_run_manifest
from core.models import load_bridge_model
from core.patching import ComponentSpec
from core.verification import verify_circuit


def replay_from_manifest(
    run_json_path: Path,
    pairs_by_tier: dict[str, list[dict[str, Any]]],
    clean_target: str,
    corrupted_target: str,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Re-run an experiment from its frozen run.json manifest and check metric reproducibility within `tol`."""
    manifest = json.loads(Path(run_json_path).read_text(encoding="utf-8"))
    validate_run_manifest(manifest)

    model_id = str(manifest["model_id"])
    run_type = str(manifest["run_type"])
    seed = int(manifest["seed"])
    cfg = dict(manifest.get("config", {}))
    orig_metrics = dict(manifest.get("metrics", {}))
    loaded = load_bridge_model(model_id, device="cpu")

    diffs: dict[str, float] = {}

    if run_type == "gate":
        tier = str(cfg.get("tier", "T1"))
        pairs = pairs_by_tier[tier]
        assert compute_data_hash(pairs) == manifest["data_hash"], "Dataset hash mismatch on replay"
        replayed = run_gate_0(
            loaded=loaded,
            pairs=pairs,
            clean_target=clean_target,
            corrupted_target=corrupted_target,
            behaviour_id=str(manifest.get("behaviour_id") or "replay"),
            tier=tier,
            artifacts_dir=None,
            seed=seed,
        )
        s = replayed.summary
        diffs["mean_clean_logit_diff"] = abs(s.mean_clean_logit_diff - float(orig_metrics["mean_clean_logit_diff"]))
        diffs["mean_corrupted_logit_diff"] = abs(
            s.mean_corrupted_logit_diff - float(orig_metrics["mean_corrupted_logit_diff"])
        )
        diffs["correct_sign_fraction"] = abs(s.correct_sign_fraction - float(orig_metrics["correct_sign_fraction"]))

    elif run_type == "attribution":
        tier = str(cfg.get("tier", "T1"))
        method = str(cfg.get("method", "atp"))
        pairs = pairs_by_tier[tier]
        assert compute_data_hash(pairs) == manifest["data_hash"], "Dataset hash mismatch on replay"
        fn = run_direct_logit_attribution if method == "dla" else run_attribution_patching
        replayed = fn(
            loaded=loaded,
            pairs=pairs,
            clean_target=clean_target,
            corrupted_target=corrupted_target,
            behaviour_id=str(manifest.get("behaviour_id") or "replay"),
            tier=tier,
            artifacts_dir=None,
            seed=seed,
        )
        orig_top5 = orig_metrics.get("top_5_components", [])
        for idx, item in enumerate(orig_top5):
            rep_item = replayed.ranked_components[idx]
            assert rep_item.component.label() == item["component"], (
                f"Top-{idx + 1} component mismatch on replay: {rep_item.component.label()} != {item['component']}"
            )
            diffs[item["component"]] = abs(rep_item.score - float(item["score"]))

    elif run_type == "verification":
        comps = [
            ComponentSpec(layer=c["layer"], kind=c["kind"], index=c.get("index"))
            for c in cfg["components"]
        ]
        replayed = verify_circuit(
            loaded=loaded,
            behaviour_id=str(manifest.get("behaviour_id") or "replay"),
            pairs_by_tier=pairs_by_tier,
            clean_target=clean_target,
            corrupted_target=corrupted_target,
            circuit_id=str(cfg.get("circuit_id", "replay")),
            components=comps,
            data_hash=str(manifest["data_hash"]),
            artifacts_dir=None,
            seed=seed,
        )
        v = replayed.report
        diffs["t1_faithfulness"] = abs(v["faithfulness"]["value"] - float(orig_metrics["t1_faithfulness"]))
        diffs["t1_completeness"] = abs(v["completeness"]["value"] - float(orig_metrics["t1_completeness"]))
        diffs["t2_faithfulness"] = abs(
            v["held_out_t2"]["faithfulness"]["value"] - float(orig_metrics["t2_faithfulness"])
        )
        diffs["t2_completeness"] = abs(
            v["held_out_t2"]["completeness"]["value"] - float(orig_metrics["t2_completeness"])
        )
    else:
        raise ValueError(f"Unsupported run_type for replay: {run_type}")

    max_diff = max(diffs.values(), default=0.0)
    matched = max_diff <= tol
    return {
        "run_id": manifest["run_id"],
        "run_type": run_type,
        "matched": matched,
        "max_diff": max_diff,
        "tolerance": tol,
        "diffs": diffs,
    }
