"""Run M2: Gate 0 decision (with 70M -> 160M escalation) and DLA/AtP screening on Python vs JS."""

from __future__ import annotations

from pathlib import Path

from core.attribution import (
    confirm_components_by_patching,
    run_attribution_patching,
    run_direct_logit_attribution,
    run_gate_0,
)
from core.behaviours import python_vs_js_punctuation_bpe_behaviour
from core.models import load_bridge_model

REPO_ROOT = Path(__file__).resolve().parents[1]
M2_ARTIFACTS = REPO_ROOT / "artifacts" / "m2"


def main() -> None:
    behaviour = python_vs_js_punctuation_bpe_behaviour()
    print(f"=== M2 Behaviour: {behaviour.name} ({behaviour.id}) ===")
    print(
        f"Targets: clean={behaviour.clean_target!r} vs corrupted={behaviour.corrupted_target!r} | "
        f"T1={len(behaviour.pairs_by_tier['T1'])}, "
        f"T2={len(behaviour.pairs_by_tier['T2'])}, "
        f"T3={len(behaviour.pairs_by_tier['T3'])}"
    )

    chosen_model = None
    for candidate_id in ("pythia-70m-deduped", "pythia-160m-deduped"):
        print(f"\n--- Gate 0 on {candidate_id} (T1) ---")
        loaded = load_bridge_model(candidate_id, device="cpu")
        gate_t1 = run_gate_0(
            loaded=loaded,
            pairs=behaviour.pairs_by_tier["T1"],
            clean_target=behaviour.clean_target,
            corrupted_target=behaviour.corrupted_target,
            behaviour_id=behaviour.id,
            tier="T1",
            artifacts_dir=M2_ARTIFACTS,
            seed=42,
        )
        s = gate_t1.summary
        status = "PASS" if s.passed else "FAIL"
        print(
            f"Gate 0 [{status}] run_id={gate_t1.run_id} | "
            f"correct_sign={s.correct_sign_count}/{s.total_pairs} ({s.correct_sign_fraction:.1%}) | "
            f"mean_clean_ld={s.mean_clean_logit_diff:+.3f} | "
            f"mean_corrupted_ld={s.mean_corrupted_logit_diff:+.3f}"
        )
        for row in s.per_prompt[:5]:
            print(
                f"  {row['pair_id']}: clean={row['clean_logit_diff']:+.3f} "
                f"corr={row['corrupted_logit_diff']:+.3f} ok={row['correct_sign']} "
                f"({row['clean_prompt']!r} vs {row['corrupted_prompt']!r})"
            )

        if s.passed:
            chosen_model = loaded
            break
        print(f"Gate 0 failed on {candidate_id}; escalating to next model size...")

    if chosen_model is None:
        print("\nGate 0 failed on both Pythia-70M and Pythia-160M. Stopping before attribution.")
        return

    # Also record Gate 0 baseline on T2 (held-out) and T3 (keyword-free)
    for tier in ("T2", "T3"):
        gate_res = run_gate_0(
            loaded=chosen_model,
            pairs=behaviour.pairs_by_tier[tier],
            clean_target=behaviour.clean_target,
            corrupted_target=behaviour.corrupted_target,
            behaviour_id=behaviour.id,
            tier=tier,
            artifacts_dir=M2_ARTIFACTS,
            seed=42,
        )
        s = gate_res.summary
        print(
            f"\nTier {tier} baseline ({chosen_model.spec.id}) run_id={gate_res.run_id} | "
            f"correct_sign={s.correct_sign_count}/{s.total_pairs} ({s.correct_sign_fraction:.1%}) | "
            f"mean_clean_ld={s.mean_clean_logit_diff:+.3f} | "
            f"mean_corrupted_ld={s.mean_corrupted_logit_diff:+.3f}"
        )

    # Screen with DLA and AtP on T1
    print(f"\n--- Direct Logit Attribution (DLA, Observed) on {chosen_model.spec.id} (T1) ---")
    dla = run_direct_logit_attribution(
        loaded=chosen_model,
        pairs=behaviour.pairs_by_tier["T1"],
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        behaviour_id=behaviour.id,
        tier="T1",
        artifacts_dir=M2_ARTIFACTS,
        seed=42,
    )
    print(f"DLA run_id={dla.run_id} (evidence=observed)")
    for i, item in enumerate(dla.ranked_components[:8], 1):
        print(f"  #{i}: {item.component.label():8s} score={item.score:+.4f}")

    print(f"\n--- Attribution Patching (AtP, Observed) on {chosen_model.spec.id} (T1) ---")
    atp = run_attribution_patching(
        loaded=chosen_model,
        pairs=behaviour.pairs_by_tier["T1"],
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        behaviour_id=behaviour.id,
        tier="T1",
        artifacts_dir=M2_ARTIFACTS,
        seed=42,
    )
    print(f"AtP run_id={atp.run_id} (evidence=observed)")
    for i, item in enumerate(atp.ranked_components[:8], 1):
        print(f"  #{i}: {item.component.label():8s} score={item.score:+.4f}")

    # Confirm top-6 AtP nominees with real activation patching (Tested)
    top_nominees = [item.component for item in atp.ranked_components[:6]]
    print(f"\n--- Real Activation Patching Confirmation (Tested) on top-6 AtP nominees ---")
    confirmed = confirm_components_by_patching(
        loaded=chosen_model,
        pairs=behaviour.pairs_by_tier["T1"],
        clean_target=behaviour.clean_target,
        corrupted_target=behaviour.corrupted_target,
        components=top_nominees,
        seed=42,
    )
    for row in confirmed:
        print(
            f"  {row['component']:8s} delta={row['delta_logit_diff']:+.4f} "
            f"recovery={row['recovery']:+.4f} "
            f"(corr={row['corrupted_metric']:+.3f} -> int={row['intervened_metric']:+.3f}, clean={row['clean_metric']:+.3f})"
        )


if __name__ == "__main__":
    main()
