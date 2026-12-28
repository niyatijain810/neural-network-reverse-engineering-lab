# Neural Network Reverse Engineering Lab — Agent Rules

These rules apply to every agent and worker operating in this repository.

## Core Scientific & Engineering Rules

- Never invent, mock or hardcode experimental results. No run means an empty state.
- Use `TransformerBridge`. Do not use `HookedTransformer`.
- Do not change pinned versions without asking.
- Do not edit `contracts/` or `tests/known_answer/` to make a test pass.
- Never lower a verification threshold. Report the failure.
- Every tensor operation states its shape in a comment or assertion.
- Every result writes `run.json` with seed, versions and data hash.
- Only the Colab worker touches the Colab runtime.
- Stay inside your assigned folder.

## Architecture Notes & Traps

- **TransformerLens 4.x**: Use `TransformerBridge.boot_transformers(...)` (not `HookedTransformer`).
- **Parallel vs. sequential layers**: Pythia runs attention and MLP **in parallel** within a layer; path patching must not let a layer's attention feed the same layer's MLP. GPT-2 is sequential. Both topologies must be handled explicitly.
- **Equal token lengths**: Every clean/corrupted prompt pair must have the exact same token length. Reject unequal pairs with the offending pair shown.
- **Evidence levels**: Every claim carries exactly one level: `observed`, `tested`, or `verified`. Attribution scores and SAE features are `observed`; interventions are `tested`; only a circuit passing all verification bar tests on held-out prompts (T2) is `verified`.

## Frozen Verification Bar (`contracts/thresholds.json`)

- **Gate 0**: Correct sign on >= 90% of pairs.
- **Faithfulness**: >= 0.80
- **Completeness**: <= 0.20
- **Minimality**: Drop >= 0.02 per removed component
- **Random baseline**: > 95th percentile of 100 random circuits of the same size
- **Held-out (T2)**: Same thresholds as above
- **T3**: Reported as-is with no pass mark

## Repository Layout

```text
core/        models, hooks, patching, metrics, verification
api/         FastAPI routes, jobs, database
web/         React app
colab/       sweep and SAE scripts
contracts/   API schema, run.json schema, and thresholds (frozen before swarming)
tests/       known-answer tests (tests/known_answer/) and unit tests
artifacts/   run outputs (not in Git)
AGENTS.md    project rules
```
