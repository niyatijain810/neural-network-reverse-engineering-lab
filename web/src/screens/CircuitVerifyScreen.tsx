import { useState } from "react";
import { api } from "../api";
import { EvidenceStamp } from "../components/EvidenceStamp";
import {
  componentLabel,
  type Behaviour,
  type CircuitRecord,
  type ComponentRef,
  type ModelSpec,
} from "../types";

interface Props {
  behaviour: Behaviour;
  model: ModelSpec;
  selectedComponents: ComponentRef[];
  activeCircuit: CircuitRecord | null;
  onSelectionChanged: (comps: ComponentRef[]) => void;
  onCircuitUpdated: (c: CircuitRecord) => void;
  onOpenReport: () => void;
}

export function CircuitVerifyScreen({
  behaviour,
  model,
  selectedComponents,
  activeCircuit,
  onSelectionChanged,
  onCircuitUpdated,
  onOpenReport,
}: Props) {
  const [name, setName] = useState(activeCircuit?.name ?? "Candidate circuit");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sweepResult, setSweepResult] = useState<Record<string, any> | null>(null);

  const comps = activeCircuit?.components ?? selectedComponents;
  const edges = activeCircuit?.edges ?? [];
  const verification = activeCircuit?.verification as Record<string, any> | null;

  async function handleAutoFindCircuit() {
    setError(null);
    setBusy("Running F10 threshold sweep (faithfulness vs. circuit size)…");
    try {
      const res = await api.searchCircuit(behaviour.id, 42);
      setSweepResult(res);
      const foundComps = (res.candidate_components as ComponentRef[]) ?? [];
      if (foundComps.length > 0) {
        onSelectionChanged(foundComps);
        const created = await api.createCircuit({
          behaviour_id: behaviour.id,
          name: `Auto-search circuit (${foundComps.length}/${res.total_model_components})`,
          components: foundComps,
          edges: [],
        });
        setName(created.name);
        onCircuitUpdated(created);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function handleSaveCircuit() {
    if (selectedComponents.length === 0) {
      setError("Select at least one component in Component map or Patching lab first.");
      return;
    }
    setError(null);
    setBusy("Saving circuit…");
    try {
      const created = await api.createCircuit({
        behaviour_id: behaviour.id,
        name,
        components: selectedComponents,
        edges: [],
      });
      onCircuitUpdated(created);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function handleTraceEdges() {
    if (!activeCircuit) return;
    setError(null);
    setBusy("Tracing edges via path patching…");
    try {
      const updated = await api.traceCircuit(activeCircuit.id, "T1");
      onCircuitUpdated(updated);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function handleVerify() {
    if (!activeCircuit) return;
    setError(null);
    setBusy("Running 5-test verification bar (T1, T2, 100 random circuits, T3)…");
    try {
      const report = await api.verifyCircuit(activeCircuit.id);
      onCircuitUpdated({
        ...activeCircuit,
        evidence_level: (report.evidence_level as CircuitRecord["evidence_level"]) ?? "tested",
        verification: report,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  // Build left-to-right SVG layout by layer
  const svgWidth = 640;
  const svgHeight = 280;
  const byLayer = new Map<number, ComponentRef[]>();
  for (const c of comps) {
    const arr = byLayer.get(c.layer) ?? [];
    arr.push(c);
    byLayer.set(c.layer, arr);
  }
  const layerKeys = Array.from(byLayer.keys()).sort((a, b) => a - b);
  const colCount = Math.max(1, layerKeys.length) + 2; // embed + layers + output
  const xStep = svgWidth / (colCount + 1);

  const nodePos = new Map<string, { x: number; y: number }>();
  nodePos.set("embed", { x: xStep, y: svgHeight / 2 });
  nodePos.set("output", { x: xStep * colCount, y: svgHeight / 2 });

  layerKeys.forEach((layer, lIdx) => {
    const group = byLayer.get(layer) ?? [];
    const x = xStep * (lIdx + 2);
    const yStep = svgHeight / (group.length + 1);
    group.forEach((c, cIdx) => {
      nodePos.set(componentLabel(c), { x, y: yStep * (cIdx + 1) });
    });
  });

  const maxEdge = Math.max(
    0.05,
    ...edges.map((e) => Math.abs(typeof e.effect === "number" ? e.effect : 0)),
  );

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 12 }}>
        <div className="row">
          <h1 style={{ margin: 0 }}>4. Circuit &amp; verification</h1>
          {activeCircuit && <EvidenceStamp level={activeCircuit.evidence_level} />}
        </div>
        <div className="row">
          <input type="text" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 220 }} />
          <button className="btn" onClick={handleAutoFindCircuit} disabled={Boolean(busy)}>
            Auto-find circuit (F10)
          </button>
          <button className="btn" onClick={handleSaveCircuit} disabled={Boolean(busy)}>
            Save circuit ({selectedComponents.length})
          </button>
          <button className="btn" onClick={handleTraceEdges} disabled={Boolean(busy) || !activeCircuit}>
            Trace edges
          </button>
          <button className="btn btn-primary" onClick={handleVerify} disabled={Boolean(busy) || !activeCircuit}>
            Verify circuit
          </button>
        </div>
      </div>

      {error && (
        <div className="error-box" role="alert">
          <strong>Error:</strong> <span className="mono">{error}</span>
        </div>
      )}

      {busy && (
        <div className="panel">
          <span className="mono">{busy}</span>
        </div>
      )}

      {sweepResult && Array.isArray(sweepResult.curve) && sweepResult.curve.length > 0 && (() => {
        const pts = sweepResult.curve as Array<{
          size: number;
          t1_faithfulness: number;
          t2_faithfulness: number | null;
        }>;
        const maxS = Math.max(1, Number(sweepResult.total_model_components ?? pts[pts.length - 1].size));
        const W = 560;
        const H = 170;
        const padL = 44;
        const padR = 16;
        const padT = 16;
        const padB = 28;
        const xOf = (s: number) => padL + ((s - 1) / Math.max(1, maxS - 1)) * (W - padL - padR);
        const yOf = (v: number) => padT + (1 - Math.max(-0.2, Math.min(1.2, v)) / 1.4) * (H - padT - padB);
        const t1Path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.size).toFixed(1)},${yOf(p.t1_faithfulness).toFixed(1)}`).join(" ");
        const t2Pts = pts.filter((p) => typeof p.t2_faithfulness === "number");
        const t2Path = t2Pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.size).toFixed(1)},${yOf(p.t2_faithfulness as number).toFixed(1)}`).join(" ");
        return (
          <div className="panel">
            <div className="row-between" style={{ marginBottom: 8 }}>
              <div className="row">
                <h2 style={{ margin: 0 }}>F10 Faithfulness vs. circuit size</h2>
                <EvidenceStamp level="tested" />
              </div>
              <span className="mono muted">
                Candidate: {sweepResult.candidate_labels?.length}/{sweepResult.total_model_components} ·
                T1 faith={Number(sweepResult.candidate_metrics?.t1_faithfulness).toFixed(3)} ·
                T2 faith={sweepResult.candidate_metrics?.t2_faithfulness != null ? Number(sweepResult.candidate_metrics.t2_faithfulness).toFixed(3) : "—"}
              </span>
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxWidth: 680, height: "auto", background: "var(--surface)", borderRadius: 4 }}>
              <line x1={padL} y1={yOf(0.8)} x2={W - padR} y2={yOf(0.8)} stroke="var(--verified)" strokeDasharray="4 3" strokeWidth={1.5} />
              <text x={W - padR - 4} y={yOf(0.8) - 4} textAnchor="end" fontSize={11} fontFamily="var(--font-mono)" fill="var(--verified)">
                0.80 bar
              </text>
              <line x1={padL} y1={yOf(0)} x2={W - padR} y2={yOf(0)} stroke="var(--border)" strokeWidth={1} />
              <path d={t1Path} fill="none" stroke="var(--positive)" strokeWidth={2} />
              {t2Path && <path d={t2Path} fill="none" stroke="var(--negative)" strokeWidth={2} strokeDasharray="5 3" />}
              <text x={padL} y={H - 6} fontSize={11} fontFamily="var(--font-mono)" fill="var(--ink-muted)">
                size 1 → {maxS} components (orange = T1, blue dashed = held-out T2)
              </text>
            </svg>
          </div>
        );
      })()}

      {comps.length === 0 ? (
        <div className="panel">
          <div className="empty-state">
            No candidate circuit components selected yet. Select components in Component map or Patching lab.
          </div>
        </div>
      ) : (
        <div className="map-split">
          <div className="panel">
            <div className="row-between" style={{ marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>Circuit graph ({model.architecture} topology)</h2>
              <span className="muted">Line width = measured edge effect</span>
            </div>
            <svg
              viewBox={`0 0 ${svgWidth} ${svgHeight}`}
              style={{ width: "100%", height: "auto", background: "var(--surface)", borderRadius: 4 }}
              role="img"
              aria-label="Circuit diagram"
            >
              {/* Default light guides from embed and to output */}
              {comps.map((c) => {
                const p = nodePos.get(componentLabel(c))!;
                const emb = nodePos.get("embed")!;
                const out = nodePos.get("output")!;
                return (
                  <g key={`guide-${componentLabel(c)}`} opacity={0.25}>
                    <line x1={emb.x + 28} y1={emb.y} x2={p.x - 32} y2={p.y} stroke="var(--ink)" strokeWidth={1} />
                    <line x1={p.x + 32} y1={p.y} x2={out.x - 28} y2={out.y} stroke="var(--ink)" strokeWidth={1} />
                  </g>
                );
              })}

              {/* Traced causal edges */}
              {edges.map((e, i) => {
                const s = nodePos.get(componentLabel(e.source));
                const t = nodePos.get(componentLabel(e.target));
                if (!s || !t) return null;
                const eff = typeof e.effect === "number" ? e.effect : 0;
                const w = 1 + (Math.abs(eff) / maxEdge) * 4;
                const stroke = eff >= 0 ? "var(--positive)" : "var(--negative)";
                return (
                  <g key={`edge-${i}`}>
                    <line x1={s.x + 32} y1={s.y} x2={t.x - 32} y2={t.y} stroke={stroke} strokeWidth={w} />
                  </g>
                );
              })}

              {/* Embed & output */}
              {["embed", "output"].map((id) => {
                const p = nodePos.get(id)!;
                return (
                  <g key={id}>
                    <rect
                      x={p.x - 30}
                      y={p.y - 14}
                      width={60}
                      height={28}
                      rx={4}
                      fill="var(--panel)"
                      stroke="var(--border)"
                    />
                    <text
                      x={p.x}
                      y={p.y + 4}
                      textAnchor="middle"
                      fontFamily="var(--font-mono)"
                      fontSize={12}
                      fill="var(--ink)"
                    >
                      {id}
                    </text>
                  </g>
                );
              })}

              {/* Circuit components */}
              {comps.map((c) => {
                const lbl = componentLabel(c);
                const p = nodePos.get(lbl)!;
                return (
                  <g key={lbl}>
                    <rect
                      x={p.x - 34}
                      y={p.y - 16}
                      width={68}
                      height={32}
                      rx={4}
                      fill="var(--panel)"
                      stroke="var(--ink)"
                      strokeWidth={1.5}
                    />
                    <text
                      x={p.x}
                      y={p.y + 4}
                      textAnchor="middle"
                      fontFamily="var(--font-mono)"
                      fontSize={12}
                      fontWeight={600}
                      fill="var(--ink)"
                    >
                      {lbl}
                    </text>
                  </g>
                );
              })}
            </svg>

            {edges.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <h3>Measured path edges</h3>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Edge</th>
                      <th className="num">Path effect (logit diff)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {edges.map((e, i) => (
                      <tr key={i}>
                        <td className="mono">
                          {componentLabel(e.source)} → {componentLabel(e.target)}
                        </td>
                        <td className={`num ${(e.effect ?? 0) >= 0 ? "pos-text" : "neg-text"}`}>
                          {typeof e.effect === "number" ? `${e.effect >= 0 ? "+" : ""}${e.effect.toFixed(4)}` : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="panel">
            <div className="row-between" style={{ marginBottom: 8 }}>
              <h2 style={{ margin: 0 }}>Verification</h2>
              {verification && (
                <EvidenceStamp level={verification.evidence_level as CircuitRecord["evidence_level"]} />
              )}
            </div>

            {!verification ? (
              <div className="empty-state">
                Save the circuit and click <strong>Verify circuit</strong> to run all five tests.
              </div>
            ) : (
              <div>
                <table className="data-table" style={{ marginBottom: 12 }}>
                  <thead>
                    <tr>
                      <th>Test</th>
                      <th className="num">T1</th>
                      <th className="num">T2</th>
                      <th>Bar</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Faithfulness</td>
                      <td className="num">{verification.faithfulness.value.toFixed(3)}</td>
                      <td className="num">{verification.held_out_t2.faithfulness.value.toFixed(3)}</td>
                      <td className="mono">≥ 0.80</td>
                    </tr>
                    <tr>
                      <td>Completeness</td>
                      <td className="num">{verification.completeness.value.toFixed(3)}</td>
                      <td className="num">{verification.held_out_t2.completeness.value.toFixed(3)}</td>
                      <td className="mono">≤ 0.20</td>
                    </tr>
                    <tr>
                      <td>Minimality</td>
                      <td className="num">{verification.minimality.min_drop.toFixed(3)}</td>
                      <td className="num">{verification.held_out_t2.minimality.min_drop.toFixed(3)}</td>
                      <td className="mono">≥ 0.02</td>
                    </tr>
                    <tr>
                      <td>Random 95th</td>
                      <td className="num">{verification.random_baseline.p95.toFixed(3)}</td>
                      <td className="num">{verification.held_out_t2.random_baseline.p95.toFixed(3)}</td>
                      <td className="mono">n=100</td>
                    </tr>
                    <tr>
                      <td>Held-out T2</td>
                      <td colSpan={2} className="num">
                        {verification.held_out_t2.passed ? "PASS" : "FAIL"}
                      </td>
                      <td className="mono">All 4</td>
                    </tr>
                  </tbody>
                </table>

                {verification.t3_results && (
                  <div className="muted mono" style={{ marginBottom: 12 }}>
                    T3 (unscored): faithfulness={verification.t3_results.faithfulness.value.toFixed(3)},
                    completeness={verification.t3_results.completeness.value.toFixed(3)}
                  </div>
                )}

                {verification.failed_tests?.length > 0 && (
                  <div className="error-box">
                    <strong>Failed tests:</strong>{" "}
                    <span className="mono">{verification.failed_tests.join(", ")}</span>
                    {verification.held_out_t2?.worst_prompts?.length > 0 && (
                      <div style={{ marginTop: 6 }}>
                        <div className="muted">Lowest-scoring held-out T2 prompts:</div>
                        {verification.held_out_t2.worst_prompts.slice(0, 3).map((p: any) => (
                          <div key={p.pair_id} className="mono">
                            {p.pair_id}: {p.clean_prompt} (ld={p.circuit_only_ld.toFixed(2)})
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                <button className="btn btn-primary" onClick={onOpenReport}>
                  Open Markdown report
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
