<div align="center">
  <img src="./assets/cover.svg" alt="Neural Network Reverse Engineering Lab Banner" width="100%" />

  <br />

  <img src="https://img.shields.io/badge/Python-3.11%2B-7FA8F5?style=flat-square&labelColor=1B2430" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/PyTorch-2.16-B7A1F0?style=flat-square&labelColor=1B2430" alt="PyTorch" />
  <img src="https://img.shields.io/badge/TransformerLens-4.5%20(TransformerBridge)-7FA8F5?style=flat-square&labelColor=1B2430" alt="TransformerLens" />
  <img src="https://img.shields.io/badge/FastAPI-SSE%20%2B%20SQLite-B7A1F0?style=flat-square&labelColor=1B2430" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React-19%20%2B%20TypeScript-7FA8F5?style=flat-square&labelColor=1B2430" alt="React 19" />
  <img src="https://img.shields.io/badge/Tests-pytest-F0A35E?style=flat-square&labelColor=1B2430" alt="pytest" />
</div>

<br />

A local, full-stack **mechanistic interpretability lab** for discovering, patching, and causally verifying circuits in small autoregressive transformers (`GPT-2 Small`, `Pythia-70M-deduped`, and `Pythia-160M-deduped`).

Instead of relying on visual intuition or unverified attribution scores alone, every experimental claim carries an explicit evidence level — **`observed`**, **`tested`**, or **`verified`** — enforced against frozen contracts and a strict 5-test verification bar.

> **Scientific Integrity Note:** No precomputed or mocked experimental results are committed to Git. Empty states appear until you execute a real local or Colab run. See [`AGENTS.md`](./AGENTS.md) for the full engineering and scientific rules governing this repository.

---

## Key Capabilities

- **Explicit `TransformerBridge` Model Loading:** Uses `TransformerBridge.boot_transformers(...)` (TransformerLens 4.x) instead of legacy `HookedTransformer`, handling sequential (`gpt2`) and parallel (`pythia-*`) attention/MLP topologies explicitly.
- **Equal-Length Prompt Pair Validation:** Rejects mismatched clean/corrupted prompt pairs upfront and reports the offending pair.
- **Attribution & Direct Logit Attribution:** Computes component attribution and direct logit attribution before causal intervention.
- **Activation & Path Patching:** Supports targeted component interventions while respecting parallel-layer causality (Pythia attention cannot patch into the same layer's MLP).
- **5-Test Causal Verification Bar:** Evaluates candidate circuits against frozen thresholds (`contracts/thresholds.json`) with held-out tier `T2` and random baseline comparison.
- **Pretrained SAE Inspection & Steering:** Integrates `sae-lens` to inspect layer features, reconstruction quality, and causal steering on supported models (`pythia-70m-deduped-res-sm`).
- **Live Streaming Local Workbench:** FastAPI backend with cancellable background jobs, SQLite persistence, and Server-Sent Events (SSE) connected to a 6-screen React 19 + TypeScript interface.
- **Optional Google Colab Offload:** Standalone worker scripts (`colab/`) for circuit threshold sweeps (`F10`) and small ReLU SAE training (`F11`) synced via Google Drive (`COLAB_SYNC_DIR`).

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Frontend · React 19 + TypeScript (web/)"]
        S1["Setup & Gate 0"]
        S2["Component Map"]
        S3["Patching Lab"]
        S4["Circuit Verify"]
        S5["Feature Browser"]
        S6["Report & Evidence"]
    end

    subgraph API["Backend · FastAPI + SSE (api/)"]
        R["REST Endpoints\n(24 routes)"]
        J["Job Runner &\nSSE Event Bus"]
        DB["SQLite Persistence\n(api/db.py)"]
    end

    subgraph Core["Interpretability Engine (core/)"]
        M["TransformerBridge\n(core/models.py)"]
        A["Attribution &\nPatching"]
        V["5-Test Verification\n& Replay"]
        SAE["Pretrained SAEs\n(sae-lens)"]
    end

    subgraph Contracts["Frozen Specs (contracts/)"]
        C["api.schema.json\nrun.schema.json\nthresholds.json"]
    end

    subgraph Colab["Optional GPU Worker (colab/)"]
        SW["sweep_circuits.py\ntrain_small_sae.py"]
    end

    UI <-->|"HTTP / SSE proxy (/api)"| R
    R <--> J
    R <--> DB
    J --> Core
    C -.->|"enforces"| API
    C -.->|"enforces"| Core
    SW -.->|"COLAB_SYNC_DIR\n(run.json, safetensors, parquet)"| R
```

---

## Verification Pipeline & Evidence Hierarchy

```mermaid
flowchart LR
    G["Gate 0\n(>= 90% sign match)"] --> OBS["Attribution & SAE\n[observed]"]
    OBS --> TST["Activation / Path\nPatching [tested]"]
    TST --> BAR["5-Test Verification Bar\n+ Held-out T2"]
    BAR --> VER["Markdown Report\n[verified]"]
```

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

## Allowlisted Models

Defined in [`contracts/thresholds.json`](./contracts/thresholds.json):

| Model ID | Hugging Face Name | Architecture | Layers / Heads / `d_model` | Parallel Attn+MLP | Pretrained SAE |
| --- | --- | --- | --- | --- | --- |
| `gpt2` | `openai-community/gpt2` | Sequential | 12 / 12 / 768 | No | — |
| `pythia-70m-deduped` | `EleutherAI/pythia-70m-deduped` | Parallel | 6 / 8 / 512 | Yes | `pythia-70m-deduped-res-sm` |
| `pythia-160m-deduped` | `EleutherAI/pythia-160m-deduped` | Parallel | 12 / 12 / 768 | Yes | — |

---

## API & Interface Overview

**Backend (`api/main.py`)** exposes 24 endpoints including:
- Health & status: `GET /health`, `GET /colab/status`, `GET /models`
- Behaviours & gating: `GET /behaviours/presets`, `GET/POST /behaviours`, `POST /behaviours/{id}/gate`
- Background runs & streaming: `POST /runs`, `GET /runs/{id}`, `POST /runs/{id}/cancel`, `GET /runs/{id}/events` (SSE)
- Inspection & interventions: `GET /behaviours/{id}/attention/{layer}/{head}`, `POST /interventions`
- Circuit discovery & verification: `POST /behaviours/{id}/circuit-search`, `GET/POST /circuits`, `POST /circuits/{id}/trace`, `POST /circuits/{id}/verify`, `GET /circuits/{id}/report`
- SAE features: `GET /behaviours/{id}/sae/layers`, `GET /behaviours/{id}/sae/{layer}`, `GET /features/{layer}/{index}`, `POST /features/{layer}/{index}/steer`

**Frontend (`web/src/screens/`)** organizes the workflow into six views:
1. `SetupGateScreen` — model/behaviour selection & Gate 0 check
2. `ComponentMapScreen` — layer/head attribution overview
3. `PatchingLabScreen` — targeted activation and path interventions
4. `CircuitVerifyScreen` — 5-test causal verification results
5. `FeatureBrowserScreen` — pretrained SAE feature inspection and steering
6. `ReportScreen` — exportable Markdown report with `EvidenceStamp` labels

---

## Quickstart

### Prerequisites
- Python `>= 3.11`
- Node.js & npm (for `web/`)

### 1. Backend API

```bash
git clone https://github.com/niyatijain810/neural-network-reverse-engineering-lab.git
cd neural-network-reverse-engineering-lab

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Workbench

In a second terminal:

```bash
cd web
npm install
npm run dev
```

Vite serves the UI at `http://localhost:5173` and proxies `/api` requests to `http://127.0.0.1:8000` (see [`web/vite.config.ts`](./web/vite.config.ts)).

### 3. Tests

```bash
pytest
```

The test suite covers known-answer tests (`tests/known_answer/`) as well as API, gating, attribution, verification, replay/cancellation, SAE browser, and Colab sweep unit tests.

### 4. Optional Google Colab Worker

See [`colab/README.md`](./colab/README.md) for running `sweep_circuits.py` and `train_small_sae.py` on a Colab GPU and pointing `COLAB_SYNC_DIR` to the synced artifacts folder.

---

## Repository Structure

```text
.
├── core/        # Model loading, attribution, patching, metrics, SAE, verification, replay
├── api/         # FastAPI routes, Pydantic schemas, SSE job runner, SQLite persistence
├── web/         # React 19 + TypeScript + Vite 6 workbench (6 screens)
├── colab/       # Standalone Colab sweep (F10) and small SAE training (F11) scripts
├── contracts/   # Frozen API schema, run.json schema, and verification thresholds
├── tests/       # Known-answer tests and unit test suite (pytest)
├── assets/      # Project header banner (architectural schematic)
├── AGENTS.md    # Scientific and engineering rules for contributors & agents
├── pyproject.toml
└── requirements.txt
```

---

## Roadmap

- [ ] Capture and organize real UI screenshots after a verified local run (`docs/screenshots/`)
- [ ] Document reproducible example runs with exported `run.json` provenance metadata
- [ ] Add a project `LICENSE` file
- [ ] Expand pretrained SAE release support and model allowlist where validated

---

## License

No license file is currently specified in this repository. All rights are reserved by default until a license is added.
