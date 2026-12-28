import { Fragment, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { EvidenceStamp } from "../components/EvidenceStamp";
import {
  componentLabel,
  type AttentionPatternResponse,
  type Behaviour,
  type ComponentRef,
  type ModelSpec,
  type RunRecord,
} from "../types";

interface Props {
  behaviour: Behaviour;
  model: ModelSpec;
  activeRun: RunRecord | null;
  selectedForPatch: ComponentRef[];
  onRunCompleted: (run: RunRecord) => void;
  onTogglePatchSelection: (comp: ComponentRef) => void;
  onTestComponent: (comp: ComponentRef) => void;
}

type ScoreMode = "atp" | "dla" | "patch";

export function ComponentMapScreen({
  behaviour,
  model,
  activeRun,
  selectedForPatch,
  onRunCompleted,
  onTogglePatchSelection,
  onTestComponent,
}: Props) {
  const [scoreMode, setScoreMode] = useState<ScoreMode>("atp");
  const [running, setRunning] = useState(false);
  const [runningJobId, setRunningJobId] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ step: string; done: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tableView, setTableView] = useState(false);

  // Inspected cell (row = layer, col = 0..n_heads-1 for head, n_heads for MLP)
  const [inspected, setInspected] = useState<ComponentRef | null>(null);
  const [attn, setAttn] = useState<AttentionPatternResponse | null>(null);
  const [attnLoading, setAttnLoading] = useState(false);
  const cellRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  const headScores = (activeRun?.metrics?.head_scores as number[][] | undefined) ?? null;
  const mlpScores = (activeRun?.metrics?.mlp_scores as number[] | undefined) ?? null;

  const maxAbs = (() => {
    if (!headScores || !mlpScores) return 1.0;
    let m = 1e-6;
    for (const row of headScores) for (const v of row) m = Math.max(m, Math.abs(v));
    for (const v of mlpScores) m = Math.max(m, Math.abs(v));
    return m;
  })();

  useEffect(() => {
    if (!inspected || inspected.kind !== "head" || inspected.index === null) {
      setAttn(null);
      return;
    }
    let cancelled = false;
    setAttnLoading(true);
    api
      .getAttentionPattern(behaviour.id, inspected.layer, inspected.index, "T1", 0)
      .then((res) => {
        if (!cancelled) setAttn(res);
      })
      .catch(() => {
        if (!cancelled) setAttn(null);
      })
      .finally(() => {
        if (!cancelled) setAttnLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [behaviour.id, inspected]);

  async function handleRunScreen() {
    setError(null);
    setRunning(true);
    setProgress({ step: "Starting run…", done: 0, total: 1 });
    try {
      const started = await api.startRun({
        behaviour_id: behaviour.id,
        run_type: scoreMode === "patch" ? "patching" : "attribution",
        seed: 42,
        config: { method: scoreMode, tier: "T1" },
      });
      setRunningJobId(started.run_id);

      api.streamRunEvents(started.run_id, async (ev) => {
        setProgress({
          step: ev.step ?? ev.status,
          done: ev.done ?? 0,
          total: ev.total ?? 1,
        });
        if (ev.status === "completed") {
          const full = await api.getRun(started.run_id);
          onRunCompleted(full);
          setRunning(false);
          setRunningJobId(null);
        } else if (ev.status === "failed") {
          setError(ev.error ?? "Run failed.");
          setRunning(false);
          setRunningJobId(null);
        } else if (ev.status === "cancelled") {
          setRunning(false);
          setRunningJobId(null);
        }
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setRunning(false);
      setRunningJobId(null);
    }
  }

  async function handleCancelRun() {
    if (!runningJobId) return;
    try {
      await api.cancelRun(runningJobId);
      setRunning(false);
      setRunningJobId(null);
    } catch {
      // ignore
    }
  }

  function cellBg(val: number): string {
    const norm = Math.min(1, Math.abs(val) / maxAbs);
    const pct = Math.round(norm * 65);
    if (val >= 0) {
      return `color-mix(in srgb, var(--positive) ${pct}%, var(--panel))`;
    }
    return `color-mix(in srgb, var(--negative) ${pct}%, var(--panel))`;
  }

  function isSelectedForPatch(c: ComponentRef): boolean {
    return selectedForPatch.some((s) => s.layer === c.layer && s.kind === c.kind && s.index === c.index);
  }

  function handleCellKeyDown(e: React.KeyboardEvent, layer: number, col: number, comp: ComponentRef) {
    const maxCol = model.n_heads; // last column is MLP
    let nextLayer = layer;
    let nextCol = col;
    if (e.key === "ArrowUp") nextLayer = Math.min(model.n_layers - 1, layer + 1);
    else if (e.key === "ArrowDown") nextLayer = Math.max(0, layer - 1);
    else if (e.key === "ArrowLeft") nextCol = Math.max(0, col - 1);
    else if (e.key === "ArrowRight") nextCol = Math.min(maxCol, col + 1);
    else if (e.key === "Enter" && e.shiftKey) {
      e.preventDefault();
      onTogglePatchSelection(comp);
      return;
    } else if (e.key === "Enter") {
      e.preventDefault();
      setInspected(comp);
      return;
    } else {
      return;
    }
    e.preventDefault();
    cellRefs.current[`${nextLayer}-${nextCol}`]?.focus();
  }

  const inspectedScore = (() => {
    if (!inspected || !headScores || !mlpScores) return null;
    if (inspected.kind === "mlp") return mlpScores[inspected.layer] ?? null;
    if (inspected.kind === "head" && inspected.index !== null) {
      return headScores[inspected.layer]?.[inspected.index] ?? null;
    }
    return null;
  })();

  const layersDesc = Array.from({ length: model.n_layers }, (_, i) => model.n_layers - 1 - i);
  const cols = [...Array.from({ length: model.n_heads }, (_, h) => `H${h}`), "MLP"];

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 12 }}>
        <div className="row">
          <h1 style={{ margin: 0 }}>2. Component map</h1>
          {activeRun && <EvidenceStamp level={activeRun.evidence_level} />}
        </div>
        <div className="row">
          <label className="row">
            <span className="muted">Score:</span>
            <select
              value={scoreMode}
              onChange={(e) => setScoreMode(e.target.value as ScoreMode)}
              disabled={running}
            >
              <option value="atp">Attribution patching (Observed)</option>
              <option value="dla">Direct logit attribution (Observed)</option>
              <option value="patch">Real activation patching (Tested)</option>
            </select>
          </label>
          <button className="btn btn-primary" onClick={handleRunScreen} disabled={running}>
            {running ? "Running…" : "Run screen"}
          </button>
          <button className="btn" onClick={() => setTableView((v) => !v)} disabled={!headScores}>
            {tableView ? "Heatmap view" : "Table view"}
          </button>
        </div>
      </div>

      {activeRun?.stale && (
        <div className="stale-banner">
          <span>This result used older prompts.</span>
          <button className="btn" onClick={handleRunScreen} disabled={running}>
            Re-run
          </button>
        </div>
      )}

      {error && (
        <div className="error-box" role="alert">
          <strong>Run failed:</strong> <span className="mono">{error}</span>
        </div>
      )}

      {running && progress && (
        <div className="panel">
          <div className="row-between">
            <span>{progress.step}</span>
            <div className="row">
              <span className="mono">
                {progress.done} / {progress.total}
              </span>
              <button className="btn" onClick={handleCancelRun}>
                Cancel
              </button>
            </div>
          </div>
        </div>
      )}

      {!headScores || !mlpScores ? (
        <div className="panel">
          <div className="empty-state">
            No component screen run yet. Choose a score method and click <strong>Run screen</strong>.
          </div>
        </div>
      ) : (
        <div className="map-split">
          <div className="panel">
            <div className="row-between" style={{ marginBottom: 8 }}>
              <span className="muted">
                Run <span className="mono">{activeRun?.run_id}</span> · Arrow keys navigate · Enter opens ·
                Shift+Enter adds to patching selection
              </span>
              <span className="muted">
                <span className="pos-text">Orange = positive</span> ·{" "}
                <span className="neg-text">Blue = negative</span>
              </span>
            </div>

            {tableView ? (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Component</th>
                    <th className="num">Score</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {((activeRun?.metrics?.ranked as Array<{ label: string; layer: number; kind: "head" | "mlp"; index: number | null; score: number }>) ?? []).map(
                    (item) => {
                      const comp: ComponentRef = { layer: item.layer, kind: item.kind, index: item.index };
                      return (
                        <tr key={item.label}>
                          <td className="mono">{item.label}</td>
                          <td className={`num ${item.score >= 0 ? "pos-text" : "neg-text"}`}>
                            {item.score >= 0 ? "+" : ""}
                            {item.score.toFixed(4)}
                          </td>
                          <td>
                            <button className="btn" onClick={() => onTestComponent(comp)}>
                              Test this
                            </button>
                          </td>
                        </tr>
                      );
                    },
                  )}
                </tbody>
              </table>
            ) : (
              <div className="heatmap-scroll">
                <div
                  className="heatmap-grid"
                  style={{ gridTemplateColumns: `44px repeat(${cols.length}, 56px)` }}
                >
                  <div className="hm-header"></div>
                  {cols.map((c) => (
                    <div key={c} className="hm-header">
                      {c}
                    </div>
                  ))}

                  {layersDesc.map((layer) => (
                    <Fragment key={`row-${layer}`}>
                      <div className="hm-header" style={{ display: "flex", alignItems: "center" }}>
                        L{layer}
                      </div>
                      {Array.from({ length: model.n_heads }, (_, head) => {
                        const val = headScores[layer][head];
                        const comp: ComponentRef = { layer, kind: "head", index: head };
                        const isInsp =
                          inspected?.layer === layer && inspected?.kind === "head" && inspected?.index === head;
                        return (
                          <button
                            key={`cell-${layer}-${head}`}
                            ref={(el) => {
                              cellRefs.current[`${layer}-${head}`] = el;
                            }}
                            className={`hm-cell ${isInsp ? "selected-inspect" : ""} ${
                              isSelectedForPatch(comp) ? "selected-patch" : ""
                            }`}
                            style={{ background: cellBg(val) }}
                            onClick={(e) => {
                              if (e.shiftKey) onTogglePatchSelection(comp);
                              else setInspected(comp);
                            }}
                            onKeyDown={(e) => handleCellKeyDown(e, layer, head, comp)}
                            title={`L${layer}.H${head}: ${val >= 0 ? "+" : ""}${val.toFixed(4)}`}
                          >
                            <span>
                              {val >= 0 ? "+" : ""}
                              {val.toFixed(2)}
                            </span>
                          </button>
                        );
                      })}
                      {(() => {
                        const val = mlpScores[layer];
                        const comp: ComponentRef = { layer, kind: "mlp", index: null };
                        const isInsp = inspected?.layer === layer && inspected?.kind === "mlp";
                        return (
                          <button
                            key={`cell-${layer}-mlp`}
                            ref={(el) => {
                              cellRefs.current[`${layer}-${model.n_heads}`] = el;
                            }}
                            className={`hm-cell ${isInsp ? "selected-inspect" : ""} ${
                              isSelectedForPatch(comp) ? "selected-patch" : ""
                            }`}
                            style={{ background: cellBg(val) }}
                            onClick={(e) => {
                              if (e.shiftKey) onTogglePatchSelection(comp);
                              else setInspected(comp);
                            }}
                            onKeyDown={(e) => handleCellKeyDown(e, layer, model.n_heads, comp)}
                            title={`L${layer}.MLP: ${val >= 0 ? "+" : ""}${val.toFixed(4)}`}
                          >
                            <span>
                              {val >= 0 ? "+" : ""}
                              {val.toFixed(2)}
                            </span>
                          </button>
                        );
                      })()}
                    </Fragment>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="panel">
            {!inspected ? (
              <div className="empty-state">Click or press Enter on any cell to inspect it.</div>
            ) : (
              <div>
                <div className="row-between" style={{ marginBottom: 8 }}>
                  <h2 className="mono" style={{ margin: 0 }}>
                    {componentLabel(inspected)}
                  </h2>
                  {activeRun && <EvidenceStamp level={activeRun.evidence_level} />}
                </div>
                <div className="row-between" style={{ marginBottom: 12 }}>
                  <span className="muted">Score</span>
                  <span className="mono">
                    {inspectedScore !== null
                      ? `${inspectedScore >= 0 ? "+" : ""}${inspectedScore.toFixed(4)}`
                      : "—"}
                  </span>
                </div>

                {inspected.kind === "head" && (
                  <div style={{ marginBottom: 12 }}>
                    <h3>Attention pattern (last token)</h3>
                    {attnLoading ? (
                      <div className="muted">Loading attention weights…</div>
                    ) : attn ? (
                      <div>
                        <div className="muted mono" style={{ marginBottom: 6 }}>
                          {attn.prompt}
                        </div>
                        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                          {attn.tokens.map((tok, i) => {
                            const w = attn.pattern[attn.pattern.length - 1]?.[i] ?? 0;
                            return (
                              <div key={i} className="row-between mono" style={{ fontSize: 12 }}>
                                <span style={{ width: 72, overflow: "hidden", textOverflow: "ellipsis" }}>
                                  {JSON.stringify(tok)}
                                </span>
                                <div className="bar-track" style={{ flex: 1, height: 14 }}>
                                  <div
                                    className="bar-fill"
                                    style={{
                                      left: 0,
                                      width: `${Math.round(w * 100)}%`,
                                      background: "var(--positive)",
                                    }}
                                  />
                                </div>
                                <span style={{ width: 40, textAlign: "right" }}>{(w * 100).toFixed(0)}%</span>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    ) : (
                      <div className="muted">Attention pattern unavailable.</div>
                    )}
                  </div>
                )}

                <div className="row">
                  <button className="btn btn-primary" onClick={() => onTestComponent(inspected)}>
                    Test this {inspected.kind === "head" ? "head" : "MLP"}
                  </button>
                  <button className="btn" onClick={() => onTogglePatchSelection(inspected)}>
                    {isSelectedForPatch(inspected) ? "Remove from selection" : "Add to selection"}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
