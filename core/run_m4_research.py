"""Research runner: F10 threshold sweep + minimality pruning + full 5-test verification + Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.models import load_bridge_model
from core.patching import ComponentSpec
from core.search import run_circuit_threshold_sweep
from core.verification import render_circuit_report_markdown, verify_circuit

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "artifacts" / "final_research"


def main() -> None:
    behaviour = python_vs_js_punctuation_bpe_behaviour()
    loaded = load_bridge_model("pythia-70m-deduped", device="cpu")

    print("=== Step 1: F10 Automatic Circuit Search (AtP Threshold Sweep) ===")
    sweep = run_circuit_threshold_sweep(
        loaded=loaded,
        behaviour_id=behaviour.id,
        pairs_by_tier=behaviour.pairs_by_tier,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        data_hash=behaviour.data_hash,
        artifacts_dir=OUT_DIR,
        seed=42,
        prune_for_minimality=True,
    )

    print("\nFaithfulness vs. Circuit Size Curve (Pythia-70M, 54 total components):")
    for pt in sweep["curve"]:
        t2_f = f"{pt['t2_faithfulness']:+.3f}" if pt["t2_faithfulness"] is not None else "  —  "
        mark = " <-- PASS" if pt["meets_faith_comp_bar"] else ""
        print(
            f"  size={pt['size']:2d}/54  +{pt['added_component']:7s} | "
            f"T1 faith={pt['t1_faithfulness']:+.3f} comp={pt['t1_completeness']:+.3f} | "
            f"T2 faith={t2_f}{mark}"
        )

    print(
        f"\nPruned candidate ({len(sweep['candidate_labels'])}/54): {sweep['candidate_labels']}\n"
        f"Pruned removed ({len(sweep['pruned_removed'])}): {sweep['pruned_removed']}"
    )

    comps = [
        ComponentSpec(layer=c["layer"], kind=c["kind"], index=c.get("index"))
        for c in sweep["candidate_components"]
    ]

    print("\n=== Step 2: Full 5-Test Verification Bar (n=100 random circuits, T1 + Held-out T2 + T3) ===")
    ver = verify_circuit(
        loaded=loaded,
        behaviour_id=behaviour.id,
        pairs_by_tier=behaviour.pairs_by_tier,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        circuit_id=f"pythia70-auto-{len(comps)}",
        components=comps,
        data_hash=behaviour.data_hash,
        artifacts_dir=OUT_DIR,
        seed=42,
    )
    v = ver.report
    t2 = v["held_out_t2"]
    print(f"Overall PASS: {v['passed']} | evidence_level={v['evidence_level']} | run_id={v['run_id']}")
    print(f"  T1: faith={v['faithfulness']['value']:.3f} (>=0.80) | comp={v['completeness']['value']:.3f} (<=0.20) | min_drop={v['minimality']['min_drop']:.3f} (>=0.02) | rand_p95={v['random_baseline']['p95']:.3f}")
    print(f"  T2: faith={t2['faithfulness']['value']:.3f} (>=0.80) | comp={t2['completeness']['value']:.3f} (<=0.20) | min_drop={t2['minimality']['min_drop']:.3f} (>=0.02) | rand_p95={t2['random_baseline']['p95']:.3f}")
    print(f"  T3 (unscored): faith={v['t3_results']['faithfulness']['value']:.3f} | comp={v['t3_results']['completeness']['value']:.3f}")
    if v["failed_tests"]:
        print(f"  Failed tests: {v['failed_tests']}")

    manifest = json.loads(ver.run_json_path.read_text(encoding="utf-8")) if ver.run_json_path else None
    md = render_circuit_report_markdown(
        behaviour={
            "id": behaviour.id,
            "name": behaviour.name,
            "model_id": loaded.spec.id,
            "clean_target": behaviour.clean_target,
            "corrupted_target": behaviour.corrupted_target,
            "metric": behaviour.metric,
            "data_hash": behaviour.data_hash,
        },
        circuit={
            "id": f"pythia70-auto-{len(comps)}",
            "name": f"Pythia-70M Python vs JS ({len(comps)}/54 components)",
            "components": sweep["candidate_components"],
            "edges": [],
            "evidence_level": ver.evidence_level,
        },
        verification=v,
        manifest=manifest,
    )
    report_path = OUT_DIR / "final_circuit_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    print(f"\nSaved full Markdown report to {report_path}")


if __name__ == "__main__":
    main()
