import { useRef, useState } from "react";
import { api } from "../api";
import { EvidenceStamp } from "../components/EvidenceStamp";
import type { Behaviour, GateResult, ModelSpec, PromptPair } from "../types";

interface Props {
  models: ModelSpec[];
  behaviours: Behaviour[];
  activeBehaviour: Behaviour | null;
  gateResult: GateResult | null;
  onSelectBehaviour: (b: Behaviour) => void;
  onBehaviourCreated: (b: Behaviour) => void;
  onGateCompleted: (g: GateResult) => void;
}

export function SetupGateScreen({
  models,
  behaviours,
  activeBehaviour,
  gateResult,
  onSelectBehaviour,
  onBehaviourCreated,
  onGateCompleted,
}: Props) {
  const [name, setName] = useState(activeBehaviour?.name ?? "Python vs JS punctuation (BPE-aligned)");
  const [modelId, setModelId] = useState(activeBehaviour?.model_id ?? "pythia-70m-deduped");
  const [cleanTarget, setCleanTarget] = useState(activeBehaviour?.clean_target ?? "):");
  const [corruptedTarget, setCorruptedTarget] = useState(activeBehaviour?.corrupted_target ?? "){");
  const [pairsT1, setPairsT1] = useState<PromptPair[]>(
    activeBehaviour?.pairs_by_tier["T1"] ?? [
      { id: "t1-01", clean: "def add(a, b", corrupted: "function add(a, b" },
      { id: "t1-02", clean: "def load(path", corrupted: "function load(path" },
    ],
  );
  const [pairsT2, setPairsT2] = useState<PromptPair[]>(activeBehaviour?.pairs_by_tier["T2"] ?? []);
  const [pairsT3, setPairsT3] = useState<PromptPair[]>(activeBehaviour?.pairs_by_tier["T3"] ?? []);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  async function handleLoadPreset() {
    setError(null);
    setBusy(true);
    try {
      const presets = await api.listPresets();
      const preset = presets[0];
      if (!preset) return;
      setName(preset.name);
      setModelId(preset.model_id);
      setCleanTarget(preset.clean_target);
      setCorruptedTarget(preset.corrupted_target);
      setPairsT1(preset.pairs_by_tier["T1"] ?? []);
      setPairsT2(preset.pairs_by_tier["T2"] ?? []);
      setPairsT3(preset.pairs_by_tier["T3"] ?? []);
      const created = await api.createBehaviour({
        name: preset.name,
        model_id: preset.model_id,
        clean_target: preset.clean_target,
        corrupted_target: preset.corrupted_target,
        metric: "logit_diff",
        pairs_by_tier: preset.pairs_by_tier,
      });
      onBehaviourCreated(created);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveBehaviour() {
    setError(null);
    setBusy(true);
    try {
      const created = await api.createBehaviour({
        name,
        model_id: modelId,
        clean_target: cleanTarget,
        corrupted_target: corruptedTarget,
        metric: "logit_diff",
        pairs_by_tier: { T1: pairsT1, T2: pairsT2, T3: pairsT3 },
      });
      onBehaviourCreated(created);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleRunGate() {
    if (!activeBehaviour) {
      setError("Save or load a behaviour first before running Gate 0.");
      return;
    }
    setError(null);
    setBusy(true);
    try {
      const res = await api.runGate(activeBehaviour.id, "T1");
      onGateCompleted(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  function handleImportCsv(file: File | null) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result ?? "");
      const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
      const parsed: PromptPair[] = [];
      for (let i = 0; i < lines.length; i++) {
        const parts = lines[i].split(",");
        if (parts.length < 2) continue;
        if (i === 0 && parts[0].trim().toLowerCase() === "clean") continue;
        parsed.push({
          id: `csv-${parsed.length + 1}`,
          clean: parts[0].trim(),
          corrupted: parts[1].trim(),
        });
      }
      if (parsed.length > 0) setPairsT1(parsed);
    };
    reader.readAsText(file);
  }

  const activeModel = models.find((m) => m.id === (activeBehaviour?.model_id ?? modelId));

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 12 }}>
        <h1>1. Behaviour setup &amp; Gate 0</h1>
        <div className="row">
          <button className="btn btn-primary" onClick={handleLoadPreset} disabled={busy}>
            Load Python vs JS preset (T1/T2/T3)
          </button>
          {behaviours.length > 0 && (
            <select
              aria-label="Select saved behaviour"
              value={activeBehaviour?.id ?? ""}
              onChange={(e) => {
                const found = behaviours.find((b) => b.id === e.target.value);
                if (found) {
                  onSelectBehaviour(found);
                  setName(found.name);
                  setModelId(found.model_id);
                  setCleanTarget(found.clean_target);
                  setCorruptedTarget(found.corrupted_target);
                  setPairsT1(found.pairs_by_tier["T1"] ?? []);
                  setPairsT2(found.pairs_by_tier["T2"] ?? []);
                  setPairsT3(found.pairs_by_tier["T3"] ?? []);
                }
              }}
            >
              {behaviours.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.name} ({b.model_id})
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      {error && (
        <div className="error-box" role="alert">
          <strong>Validation / Run Error:</strong> <span className="mono">{error}</span>
        </div>
      )}

      <div className="panel">
        <div className="row" style={{ marginBottom: 12 }}>
          <label>
            <div className="muted">Behaviour name</div>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 280 }} />
          </label>
          <label>
            <div className="muted">Model (allow-listed)</div>
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.display_name} ({m.n_layers}L × {m.n_heads}H, {m.architecture})
                </option>
              ))}
            </select>
          </label>
          <label>
            <div className="muted">Clean target token</div>
            <input
              type="text"
              className="mono"
              value={cleanTarget}
              onChange={(e) => setCleanTarget(e.target.value)}
              style={{ width: 96 }}
            />
          </label>
          <label>
            <div className="muted">Corrupted target token</div>
            <input
              type="text"
              className="mono"
              value={corruptedTarget}
              onChange={(e) => setCorruptedTarget(e.target.value)}
              style={{ width: 96 }}
            />
          </label>
        </div>

        {activeModel && (
          <div className="muted mono" style={{ marginBottom: 12 }}>
            Structure: {activeModel.n_layers} layers, {activeModel.n_heads} heads/layer, d_model={activeModel.d_model},
            d_head={activeModel.d_head}, d_mlp={activeModel.d_mlp}, topology={activeModel.architecture}
          </div>
        )}

        <div className="row-between" style={{ marginBottom: 8 }}>
          <h3>T1 Contrast Prompts ({pairsT1.length} pairs; T2: {pairsT2.length}, T3: {pairsT3.length})</h3>
          <div className="row">
            <button
              className="btn"
              onClick={() =>
                setPairsT1([
                  ...pairsT1,
                  { id: `t1-${pairsT1.length + 1}`, clean: "def fn(x)", corrupted: "function fn(x)" },
                ])
              }
            >
              Add pair
            </button>
            <button className="btn" onClick={() => fileRef.current?.click()}>
              Import CSV
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".csv,text/csv"
              style={{ display: "none" }}
              onChange={(e) => handleImportCsv(e.target.files?.[0] ?? null)}
            />
            <button className="btn" onClick={handleSaveBehaviour} disabled={busy}>
              Validate &amp; save behaviour
            </button>
          </div>
        </div>

        <div style={{ maxHeight: 240, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 4 }}>
          <table className="data-table">
            <thead>
              <tr>
                <th style={{ width: 72 }}>ID</th>
                <th>Clean prompt</th>
                <th>Corrupted prompt</th>
                <th style={{ width: 64 }}></th>
              </tr>
            </thead>
            <tbody>
              {pairsT1.map((p, idx) => (
                <tr key={p.id ?? idx}>
                  <td className="mono">{p.id ?? `t1-${idx + 1}`}</td>
                  <td>
                    <input
                      type="text"
                      className="mono"
                      style={{ width: "100%" }}
                      value={p.clean}
                      onChange={(e) => {
                        const next = [...pairsT1];
                        next[idx] = { ...p, clean: e.target.value };
                        setPairsT1(next);
                      }}
                    />
                  </td>
                  <td>
                    <input
                      type="text"
                      className="mono"
                      style={{ width: "100%" }}
                      value={p.corrupted}
                      onChange={(e) => {
                        const next = [...pairsT1];
                        next[idx] = { ...p, corrupted: e.target.value };
                        setPairsT1(next);
                      }}
                    />
                  </td>
                  <td>
                    <button
                      className="btn"
                      onClick={() => setPairsT1(pairsT1.filter((_, i) => i !== idx))}
                      aria-label={`Remove pair ${idx + 1}`}
                    >
                      ×
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <div className="row-between" style={{ marginBottom: 12 }}>
          <div className="row">
            <h2 style={{ margin: 0 }}>Gate 0 check</h2>
            {gateResult && <EvidenceStamp level={gateResult.evidence_level} />}
          </div>
          <button
            className="btn btn-primary"
            onClick={handleRunGate}
            disabled={busy || !activeBehaviour}
          >
            {busy ? "Running…" : "Run gate check"}
          </button>
        </div>

        {!gateResult ? (
          <div className="empty-state">
            No runs yet. Save or load a behaviour and click <strong>Run gate check</strong> to start.
          </div>
        ) : (
          <div>
            <div className="row" style={{ marginBottom: 12, gap: 24 }}>
              <div>
                <div className="muted">Gate 0 status (threshold ≥ 90%)</div>
                <strong className={gateResult.passed ? "pos-text" : "neg-text"}>
                  {gateResult.passed ? "PASS — next steps unlocked" : "FAIL — move to larger model or revise prompts"}
                </strong>
              </div>
              <div>
                <div className="muted">Correct sign</div>
                <span className="mono">
                  {gateResult.correct_sign_count} of {gateResult.total_pairs} (
                  {(gateResult.correct_sign_fraction * 100).toFixed(1)}%)
                </span>
              </div>
              <div>
                <div className="muted">Mean clean logit diff</div>
                <span className="mono">{gateResult.mean_clean_logit_diff.toFixed(3)}</span>
              </div>
              <div>
                <div className="muted">Mean corrupted logit diff</div>
                <span className="mono">{gateResult.mean_corrupted_logit_diff.toFixed(3)}</span>
              </div>
              <div>
                <div className="muted">Run ID</div>
                <span className="mono">{gateResult.run_id}</span>
              </div>
            </div>

            <div style={{ maxHeight: 260, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 4 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Pair</th>
                    <th>Clean prompt</th>
                    <th>Corrupted prompt</th>
                    <th className="num">Clean LD</th>
                    <th className="num">Corrupted LD</th>
                    <th>Sign</th>
                  </tr>
                </thead>
                <tbody>
                  {gateResult.per_prompt.map((row) => (
                    <tr key={row.pair_id}>
                      <td className="mono">{row.pair_id}</td>
                      <td className="mono">{row.clean_prompt}</td>
                      <td className="mono">{row.corrupted_prompt}</td>
                      <td className={`num ${row.clean_logit_diff > 0 ? "pos-text" : "neg-text"}`}>
                        {row.clean_logit_diff >= 0 ? "+" : ""}
                        {row.clean_logit_diff.toFixed(3)}
                      </td>
                      <td className={`num ${row.corrupted_logit_diff < 0 ? "neg-text" : "pos-text"}`}>
                        {row.corrupted_logit_diff >= 0 ? "+" : ""}
                        {row.corrupted_logit_diff.toFixed(3)}
                      </td>
                      <td className="mono">{row.correct_sign ? "OK" : "FAIL"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
