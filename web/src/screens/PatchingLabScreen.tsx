import { useState } from "react";
import { api } from "../api";
import { EvidenceStamp } from "../components/EvidenceStamp";
import {
  componentLabel,
  type Behaviour,
  type ComponentRef,
  type InterventionResult,
  type ModelSpec,
} from "../types";

interface Props {
  behaviour: Behaviour;
  model: ModelSpec;
  selectedComponents: ComponentRef[];
  lastResult: InterventionResult | null;
  onChangeSelection: (comps: ComponentRef[]) => void;
  onInterventionCompleted: (res: InterventionResult) => void;
  onSendToCircuit: (comps: ComponentRef[]) => void;
}

export function PatchingLabScreen({
  behaviour,
  model,
  selectedComponents,
  lastResult,
  onChangeSelection,
  onInterventionCompleted,
  onSendToCircuit,
}: Props) {
  const [method, setMethod] = useState<"patch" | "resample" | "zero">("patch");
  const [posMode, setPosMode] = useState<"all" | "last" | "custom">("all");
  const [customPos, setCustomPos] = useState("0");
  const [addLayer, setAddLayer] = useState(0);
  const [addKind, setAddKind] = useState<"head" | "mlp">("mlp");
  const [addHead, setAddHead] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function handleAddComponent() {
    const comp: ComponentRef = {
      layer: addLayer,
      kind: addKind,
      index: addKind === "head" ? addHead : null,
    };
    const exists = selectedComponents.some(
      (c) => c.layer === comp.layer && c.kind === comp.kind && c.index === comp.index,
    );
    if (!exists) {
      onChangeSelection([...selectedComponents, comp]);
    }
  }

  async function handleRun() {
    if (selectedComponents.length === 0) {
      setError("Select at least one component to intervene on.");
      return;
    }
    setError(null);
    setBusy(true);
    try {
      const positions: "all" | "last" | number[] =
        posMode === "custom"
          ? customPos
              .split(",")
              .map((s) => Number(s.trim()))
              .filter((n) => Number.isInteger(n))
          : posMode;
      const res = await api.runIntervention({
        behaviour_id: behaviour.id,
        components: selectedComponents,
        method,
        positions,
        tier: "T1",
        seed: 42,
        n_random_baseline: 12,
      });
      onInterventionCompleted(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const barItems = lastResult
    ? [
        { label: "Corrupted", val: lastResult.corrupted_metric, color: "var(--negative)" },
        { label: "Intervened", val: lastResult.intervened_metric, color: "var(--positive)" },
        { label: "Clean", val: lastResult.clean_metric, color: "var(--ink)" },
        ...(lastResult.random_baseline_p95 !== null
          ? [{ label: "Random, 95th", val: lastResult.random_baseline_p95, color: "var(--ink-muted)" }]
          : []),
      ]
    : [];

  const minVal = barItems.length > 0 ? Math.min(0, ...barItems.map((b) => b.val)) - 0.5 : -2;
  const maxVal = barItems.length > 0 ? Math.max(0, ...barItems.map((b) => b.val)) + 0.5 : 2;
  const span = Math.max(1e-6, maxVal - minVal);
  const zeroPct = ((0 - minVal) / span) * 100;

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 12 }}>
        <div className="row">
          <h1 style={{ margin: 0 }}>3. Patching lab</h1>
          {lastResult && <EvidenceStamp level={lastResult.evidence_level} />}
        </div>
        {selectedComponents.length > 0 && (
          <button className="btn" onClick={() => onSendToCircuit(selectedComponents)}>
            Send selection to Circuit
          </button>
        )}
      </div>

      {error && (
        <div className="error-box" role="alert">
          <strong>Intervention error:</strong> <span className="mono">{error}</span>
        </div>
      )}

      <div className="panel">
        <div style={{ marginBottom: 12 }}>
          <div className="muted" style={{ marginBottom: 6 }}>
            Selected components
          </div>
          <div className="row">
            {selectedComponents.length === 0 ? (
              <span className="muted">None selected. Add below or Shift+Enter in Component map.</span>
            ) : (
              selectedComponents.map((c) => {
                const lbl = componentLabel(c);
                return (
                  <span key={lbl} className="chip">
                    {lbl}
                    <button
                      aria-label={`Remove ${lbl}`}
                      onClick={() =>
                        onChangeSelection(
                          selectedComponents.filter(
                            (x) => !(x.layer === c.layer && x.kind === c.kind && x.index === c.index),
                          ),
                        )
                      }
                    >
                      ×
                    </button>
                  </span>
                );
              })
            )}
          </div>
        </div>

        <div className="row" style={{ marginBottom: 12 }}>
          <select value={addLayer} onChange={(e) => setAddLayer(Number(e.target.value))}>
            {Array.from({ length: model.n_layers }, (_, l) => (
              <option key={l} value={l}>
                Layer {l}
              </option>
            ))}
          </select>
          <select value={addKind} onChange={(e) => setAddKind(e.target.value as "head" | "mlp")}>
            <option value="mlp">MLP</option>
            <option value="head">Head</option>
          </select>
          {addKind === "head" && (
            <select value={addHead} onChange={(e) => setAddHead(Number(e.target.value))}>
              {Array.from({ length: model.n_heads }, (_, h) => (
                <option key={h} value={h}>
                  H{h}
                </option>
              ))}
            </select>
          )}
          <button className="btn" onClick={handleAddComponent}>
            Add component
          </button>
        </div>

        <div className="row" style={{ marginBottom: 12, gap: 24 }}>
          <div className="row">
            <span className="muted">Method:</span>
            {(["patch", "resample", "zero"] as const).map((m) => (
              <label key={m} className="row" style={{ gap: 4 }}>
                <input type="radio" name="method" checked={method === m} onChange={() => setMethod(m)} />
                <span>{m === "patch" ? "Patch" : m === "resample" ? "Resample ablate" : "Zero ablate"}</span>
              </label>
            ))}
          </div>

          <div className="row">
            <span className="muted">Positions:</span>
            {(["all", "last", "custom"] as const).map((p) => (
              <label key={p} className="row" style={{ gap: 4 }}>
                <input type="radio" name="pos" checked={posMode === p} onChange={() => setPosMode(p)} />
                <span>{p === "all" ? "All" : p === "last" ? "Last" : "Choose tokens"}</span>
              </label>
            ))}
            {posMode === "custom" && (
              <input
                type="text"
                className="mono"
                value={customPos}
                onChange={(e) => setCustomPos(e.target.value)}
                style={{ width: 96 }}
                placeholder="0,1"
              />
            )}
          </div>
        </div>

        <button
          className="btn btn-primary"
          onClick={handleRun}
          disabled={busy || selectedComponents.length === 0}
        >
          {busy ? "Running intervention…" : "Run intervention"}
        </button>
      </div>

      {!lastResult ? (
        <div className="panel">
          <div className="empty-state">No intervention run yet. Select components and click Run intervention.</div>
        </div>
      ) : (
        <>
          <div className="panel">
            <div className="row-between" style={{ marginBottom: 12 }}>
              <div className="row">
                <h2 style={{ margin: 0 }}>Intervention effect</h2>
                <EvidenceStamp level={lastResult.evidence_level} />
              </div>
              <span className="muted mono">
                run_id={lastResult.run_id} · recovery={(lastResult.recovery * 100).toFixed(1)}%
              </span>
            </div>

            <div className="bar-list">
              {barItems.map((b) => {
                const vPct = ((b.val - minVal) / span) * 100;
                const left = Math.min(zeroPct, vPct);
                const width = Math.abs(vPct - zeroPct);
                return (
                  <div key={b.label} className="bar-row">
                    <span>{b.label}</span>
                    <div className="bar-track">
                      <div className="bar-zero" style={{ left: `${zeroPct}%` }} />
                      <div
                        className="bar-fill"
                        style={{ left: `${left}%`, width: `${width}%`, background: b.color }}
                      />
                    </div>
                    <span className="num">
                      {b.val >= 0 ? "+" : ""}
                      {b.val.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="panel">
            <h3>Per-prompt results</h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Pair</th>
                  <th>Clean prompt</th>
                  <th className="num">Before</th>
                  <th className="num">After</th>
                  <th className="num">Change</th>
                </tr>
              </thead>
              <tbody>
                {lastResult.per_prompt.map((row) => (
                  <tr key={row.pair_id}>
                    <td className="mono">{row.pair_id}</td>
                    <td className="mono">{row.clean_prompt}</td>
                    <td className="num">{row.before.toFixed(3)}</td>
                    <td className="num">{row.after.toFixed(3)}</td>
                    <td className={`num ${row.change >= 0 ? "pos-text" : "neg-text"}`}>
                      {row.change >= 0 ? "+" : ""}
                      {row.change.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
