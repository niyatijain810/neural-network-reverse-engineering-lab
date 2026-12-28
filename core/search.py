"""F10: Automatic circuit search by threshold sweep and faithfulness-vs-circuit-size curve."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from core.attribution import run_attribution_patching
from core.contracts import (
    collect_versions,
    get_verification_thresholds,
    utc_now_iso,
    write_run_manifest,
)
from core.models import LoadedModel, tokenize_pairs_grouped
from core.patching import ComponentSpec
from core.verification import (
    _evaluate_keep_set,
    _precompute_tier_caches,
    all_model_components,
)


def run_circuit_threshold_sweep(
    loaded: LoadedModel,
    behaviour_id: str,
    pairs_by_tier: dict[str, list[dict[str, Any]]],
    clean_target: str,
    corrupted_target: str,
    data_hash: str,
    artifacts_dir: Path | None = None,
    seed: int = 42,
    prune_for_minimality: bool = True,
) -> dict[str, Any]:
    """Sweep circuit sizes ordered by Attribution Patching magnitude and compute faithfulness/completeness curves.

    Produces:
      - `curve`: faithfulness & completeness vs. circuit size on T1 (and held-out T2 if provided)
      - `best_candidate`: smallest circuit meeting faithfulness >= 0.80 & completeness <= 0.20 (pruned if requested),
        or the highest-faithfulness compact prefix if none meets both thresholds.
    """
    created_at = utc_now_iso()
    thresholds = get_verification_thresholds()
    faith_min = float(thresholds["faithfulness_min"])
    comp_max = float(thresholds["completeness_max"])
    min_drop_req = float(thresholds["minimality_min_drop"])

    t1_pairs = pairs_by_tier.get("T1", [])
    t2_pairs = pairs_by_tier.get("T2", [])
    if not t1_pairs:
        raise ValueError("T1 pairs are required for circuit search.")

    # 1. Rank all components by Attribution Patching on T1
    atp = run_attribution_patching(
        loaded=loaded,
        pairs=t1_pairs,
        clean_target=clean_target,
        corrupted_target=corrupted_target,
        behaviour_id=behaviour_id,
        tier="T1",
        artifacts_dir=None,
        seed=seed,
    )
    ranked = atp.ranked_components  # sorted by |score| descending
    all_comps = all_model_components(loaded)
    all_set = set(all_comps)

    # 2. Precompute clean/corrupted caches once for fast sweep
    t1_grouped = tokenize_pairs_grouped(
        loaded, t1_pairs, default_clean_target=clean_target, default_corrupted_target=corrupted_target
    )
    t1_caches = _precompute_tier_caches(loaded, t1_grouped)

    t2_grouped = (
        tokenize_pairs_grouped(
            loaded, t2_pairs, default_clean_target=clean_target, default_corrupted_target=corrupted_target
        )
        if t2_pairs
        else None
    )
    t2_caches = _precompute_tier_caches(loaded, t2_grouped) if t2_grouped is not None else None

    # Build sweep sizes: dense at small sizes (1..16), then step 2..4 up to full model
    total_comps = len(ranked)
    sweep_sizes: list[int] = []
    for k in range(1, total_comps + 1):
        if k <= 16 or k % 3 == 0 or k == total_comps:
            sweep_sizes.append(k)

    curve: list[dict[str, Any]] = []
    first_passing_k: int | None = None

    for k in sweep_sizes:
        keep_comps = [r.component for r in ranked[:k]]
        keep_set = set(keep_comps)
        comp_set = all_set - keep_set

        t1_faith, _, _, _ = _evaluate_keep_set(loaded, t1_caches, t1_grouped.total_pairs, all_comps, keep_set)
        t1_comp, _, _, _ = _evaluate_keep_set(loaded, t1_caches, t1_grouped.total_pairs, all_comps, comp_set)

        t2_faith = None
        t2_comp = None
        if t2_grouped is not None and t2_caches is not None:
            t2_faith, _, _, _ = _evaluate_keep_set(loaded, t2_caches, t2_grouped.total_pairs, all_comps, keep_set)
            t2_comp, _, _, _ = _evaluate_keep_set(loaded, t2_caches, t2_grouped.total_pairs, all_comps, comp_set)

        threshold_val = abs(ranked[k - 1].score)
        meets_bar = (t1_faith >= faith_min) and (t1_comp <= comp_max)
        if meets_bar and first_passing_k is None:
            first_passing_k = k

        curve.append(
            {
                "size": k,
                "fraction_of_model": k / float(total_comps),
                "atp_threshold": threshold_val,
                "added_component": ranked[k - 1].component.label(),
                "t1_faithfulness": t1_faith,
                "t1_completeness": t1_comp,
                "t2_faithfulness": t2_faith,
                "t2_completeness": t2_comp,
                "meets_faith_comp_bar": meets_bar,
            }
        )

    # 3. Select candidate circuit and optionally prune non-minimal components on T1
    chosen_k = first_passing_k if first_passing_k is not None else min(12, total_comps)
    candidate_comps: list[ComponentSpec] = [r.component for r in ranked[:chosen_k]]

    pruned_removed: list[str] = []
    if prune_for_minimality and len(candidate_comps) > 1:
        # Greedily remove components whose removal keeps T1 faithfulness >= faith_min AND drop < min_drop_req
        changed = True
        while changed and len(candidate_comps) > 1:
            changed = False
            cur_set = set(candidate_comps)
            cur_faith, _, _, _ = _evaluate_keep_set(
                loaded, t1_caches, t1_grouped.total_pairs, all_comps, cur_set
            )
            best_remove: ComponentSpec | None = None
            smallest_drop = float("inf")
            for c in list(candidate_comps):
                sub_set = cur_set - {c}
                sub_faith, _, _, _ = _evaluate_keep_set(
                    loaded, t1_caches, t1_grouped.total_pairs, all_comps, sub_set
                )
                drop = cur_faith - sub_faith
                if drop < smallest_drop and sub_faith >= faith_min and drop < min_drop_req:
                    # Also ensure completeness remains <= comp_max
                    sub_comp, _, _, _ = _evaluate_keep_set(
                        loaded, t1_caches, t1_grouped.total_pairs, all_comps, all_set - sub_set
                    )
                    if sub_comp <= comp_max:
                        smallest_drop = drop
                        best_remove = c
            if best_remove is not None:
                candidate_comps.remove(best_remove)
                pruned_removed.append(best_remove.label())
                changed = True

    final_set = set(candidate_comps)
    cand_t1_faith, _, _, _ = _evaluate_keep_set(loaded, t1_caches, t1_grouped.total_pairs, all_comps, final_set)
    cand_t1_comp, _, _, _ = _evaluate_keep_set(loaded, t1_caches, t1_grouped.total_pairs, all_comps, all_set - final_set)
    cand_t2_faith = None
    cand_t2_comp = None
    if t2_grouped is not None and t2_caches is not None:
        cand_t2_faith, _, _, _ = _evaluate_keep_set(loaded, t2_caches, t2_grouped.total_pairs, all_comps, final_set)
        cand_t2_comp, _, _, _ = _evaluate_keep_set(loaded, t2_caches, t2_grouped.total_pairs, all_comps, all_set - final_set)

    run_id = f"sweep-{loaded.spec.id}-{uuid.uuid4().hex[:8]}"
    run_json_path: Path | None = None
    if artifacts_dir is not None:
        run_dir = Path(artifacts_dir) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = run_dir / "results.parquet"
        pd.DataFrame(curve).to_parquet(parquet_path, index=False)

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
            "data_hash": data_hash,
            "config": {
                "search_method": "atp_threshold_sweep",
                "total_model_components": total_comps,
                "prune_for_minimality": prune_for_minimality,
            },
            "artifact_path": str(run_dir),
            "tensors_file": None,
            "results_file": parquet_path.name,
            "evidence_level": "tested",
            "metrics": {
                "first_passing_size": first_passing_k,
                "candidate_size": len(candidate_comps),
                "candidate_t1_faithfulness": cand_t1_faith,
                "candidate_t1_completeness": cand_t1_comp,
                "candidate_t2_faithfulness": cand_t2_faith,
                "candidate_t2_completeness": cand_t2_comp,
            },
            "error": None,
        }
        run_json_path = write_run_manifest(run_dir / "run.json", manifest)

    return {
        "run_id": run_id,
        "model_id": loaded.spec.id,
        "total_model_components": total_comps,
        "first_passing_size": first_passing_k,
        "pruned_removed": pruned_removed,
        "candidate_components": [c.to_dict() for c in candidate_comps],
        "candidate_labels": [c.label() for c in candidate_comps],
        "candidate_metrics": {
            "t1_faithfulness": cand_t1_faith,
            "t1_completeness": cand_t1_comp,
            "t2_faithfulness": cand_t2_faith,
            "t2_completeness": cand_t2_comp,
        },
        "curve": curve,
        "evidence_level": "tested",
        "run_json_path": str(run_json_path) if run_json_path else None,
    }
