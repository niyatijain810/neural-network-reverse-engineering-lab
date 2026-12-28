<div align="center">
  <img src="./assets/hero/nn-lab-hero.gif" alt="Neural Network Reverse Engineering Lab — Animated Circuit Trace" width="100%" />

  <br />

  <img src="https://img.shields.io/badge/Python-3.11%2B-FCEE0A?style=for-the-badge&labelColor=0B0D14" alt="Python 3.11+" />&nbsp;
  <img src="https://img.shields.io/badge/PyTorch-2.16-FF2A6D?style=for-the-badge&labelColor=0B0D14" alt="PyTorch" />&nbsp;
  <img src="https://img.shields.io/badge/TransformerLens-4.5-00E5FF?style=for-the-badge&labelColor=0B0D14" alt="TransformerLens" />&nbsp;
  <img src="https://img.shields.io/badge/FastAPI-SSE%20%2B%20SQLite-FCEE0A?style=for-the-badge&labelColor=0B0D14" alt="FastAPI" />&nbsp;
  <img src="https://img.shields.io/badge/React-19%20%2B%20TS-00E5FF?style=for-the-badge&labelColor=0B0D14" alt="React 19" />&nbsp;
  <img src="https://img.shields.io/badge/Tests-pytest-7B2CFF?style=for-the-badge&labelColor=0B0D14" alt="pytest" />
</div>

<br />

<img src="./assets/animations/div-lab.gif" alt="Scan divider" width="100%" />

A local, full-stack **mechanistic interpretability lab** for discovering, patching, and causally verifying circuits in small autoregressive transformers (`GPT-2 Small`, `Pythia-70M-deduped`, and `Pythia-160M-deduped`).

Every claim carries an explicit evidence level — **`observed`**, **`tested`**, or **`verified`** — enforced against frozen JSON contracts and a strict 5-test verification bar.

> **Scientific Integrity Note:** No precomputed or mocked experimental results are committed to Git. Empty states appear until you execute a real local or Colab run. See [`AGENTS.md`](./AGENTS.md) for all project rules.

---

## Architecture

<img src="./assets/diagrams/architecture.svg" alt="Full-stack interpretability architecture" width="100%" />

---

## Evidence Hierarchy & Verification Bar

<img src="./assets/diagrams/verification-pipeline.svg" alt="Evidence verification pipeline" width="100%" />

Frozen thresholds defined in [`contracts/thresholds.json`](./contracts/thresholds.json):

| Check | Threshold | Scope |
| --- | --- | --- |
| **Gate 0** | Correct sign on `>= 90%` of pairs | Prompt-pair sanity check |
| **Faithfulness** | `>= 0.80` | Candidate circuit |
| **Completeness** | `<= 0.20` | Complement drop check |
| **Minimality** | Drop `>= 0.02` per removed component | Pruning check |
| **Random Baseline** | `> 95th` percentile of `100` random circuits (same size) | Statistical baseline |
| **Held-Out Tier (`T2`)** | Same thresholds as above | Final `verified` gate |
| **Out-of-Distribution (`T3`)** | Reported as-is (no pass mark) | Transparency |

---

## Key Capabilities

- **Explicit `TransformerBridge` Loading:** Uses `TransformerBridge.boot_transformers(...)` (TransformerLens 4.x) instead of legacy `HookedTransformer`, separating sequential (`gpt2`) and parallel (`pythia-*`) topologies explicitly.
- **Equal-Length Prompt Pair Validation:** Rejects mismatched clean/corrupted prompt pairs upfront and identifies the offending pair.
- **Attribution, DLA & Causal Patching:** Activation and path patching respecting parallel-layer causality (Pythia attention cannot feed same-layer MLP).
- **Pretrained SAE Inspection & Steering:** Integrates `sae-lens` for `pythia-70m-deduped-res-sm` feature inspection, reconstruction quality, and steering.
- **Live Streaming Workbench:** FastAPI backend (24 endpoints), cancellable jobs, SQLite persistence, and SSE connected to a 6-screen React 19 + TypeScript UI.
- **Optional Google Colab Offload:** Standalone scripts (`colab/sweep_circuits.py`, `colab/train_small_sae.py`) synced via `COLAB_SYNC_DIR`.

---

## Allowlisted Models

| Model ID | Hugging Face Name | Architecture | Layers / Heads / `d_model` | Parallel Attn+MLP | Pretrained SAE |
| --- | --- | --- | --- | --- | --- |
| `gpt2` | `openai-community/gpt2` | Sequential | 12 / 12 / 768 | No | — |
| `pythia-70m-deduped` | `EleutherAI/pythia-70m-deduped` | Parallel | 6 / 8 / 512 | Yes | `pythia-70m-deduped-res-sm` |
| `pythia-160m-deduped` | `EleutherAI/pythia-160m-deduped` | Parallel | 12 / 12 / 768 | Yes | — |

---

## Quickstart

### 1. Backend API (Python `>= 3.11`)
```bash
git clone https://github.com/niyatijain810/neural-network-reverse-engineering-lab.git
cd neural-network-reverse-engineering-lab
python -m venv .venv
.venv\Scripts\Activate.ps1   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Workbench
```bash
cd web
npm install
npm run dev   # http://localhost:5173 (proxies /api -> http://127.0.0.1:8000)
```

### 3. Tests
```bash
pytest
```

### 4. Optional Colab Worker
See [`colab/README.md`](./colab/README.md) for GPU sweeps (`F10`) and small SAE training (`F11`).

---

## Repository Layout

```text
├── core/        # TransformerBridge, attribution, patching, SAE, verification, replay
├── api/         # FastAPI (24 routes), Pydantic v2 schemas, SSE job runner, SQLite
├── web/         # React 19 + TypeScript + Vite 6 (6 screens)
├── colab/       # Standalone sweep (F10) & small SAE training (F11) scripts
├── contracts/   # Frozen api.schema.json, run.schema.json, thresholds.json
├── tests/       # Known-answer tests & unit suite (pytest)
├── assets/      # Cyberfunk hero GIF, animated divider, SVG diagrams
└── AGENTS.md    # Scientific & engineering rules
```

## Roadmap & License
- [ ] Capture real UI screenshots after a verified local run (`docs/screenshots/`)
- [ ] Add reproducible example runs with exported `run.json` provenance
- [ ] Add a project `LICENSE` file (currently unlicensed — all rights reserved by default)

<div align="center">
  <sub>Part of <a href="https://github.com/niyatijain810">@niyatijain810</a> — Cyberfunk Developer Identity</sub>
</div>
