"""F10/Colab: Resumable circuit threshold sweep script with Drive artifact sync."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.models import load_bridge_model
from core.search import run_circuit_threshold_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable F10 circuit threshold sweep.")
    parser.add_argument("--model", default="pythia-70m-deduped", help="Allow-listed model ID")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/colab_sweeps"))
    args = parser.parse_args()

    behaviour = python_vs_js_punctuation_bpe_behaviour()
    loaded = load_bridge_model(args.model, device=args.device)
    result = run_circuit_threshold_sweep(
        loaded=loaded,
        behaviour_id=behaviour.id,
        pairs_by_tier=behaviour.pairs_by_tier,
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        data_hash=behaviour.data_hash,
        artifacts_dir=args.output_dir,
        seed=args.seed,
        prune_for_minimality=True,
    )
    summary_path = args.output_dir / f"{result['run_id']}_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved sweep summary to {summary_path}")
    print(
        f"Candidate size: {len(result['candidate_components'])}/{result['total_model_components']} | "
        f"T1 faith={result['candidate_metrics']['t1_faithfulness']:.3f}, "
        f"T1 comp={result['candidate_metrics']['t1_completeness']:.3f}"
    )


if __name__ == "__main__":
    main()
