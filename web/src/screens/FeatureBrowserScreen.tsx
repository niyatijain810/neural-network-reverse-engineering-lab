import { useEffect, useState } from "react";
import { api } from "../api";
import { EvidenceStamp } from "../components/EvidenceStamp";
import type { Behaviour } from "../types";

interface Props {
  behaviour: Behaviour;
}

interface SaeLayerInfo {
  layer: number;
  sae_id: string;
  hook_name: string;
  release: string;
  repo_id: string;
}

interface FeatureRow {
  layer: number;
  index: number;
  mean_clean: number;
  mean_corrupted: number;
  diff: number;
  max_activation: number;
}

export function FeatureBrowserScreen({ behaviour }: Props) {
  const [layers, setLayers] = useState<SaeLayerInfo[]>([]);
  const [selectedLayer, setSelectedLayer] = useState<number>(0);
  const [layerData, setLayerData] = useState<Record<string, any> | null>(null);
  const [selectedFeature, setSelectedFeature] = useState<number | null>(null);
  const [featureDetail, setFeatureDetail] = useState<Record<string, any> | null>(null);
  const [steerResult, setSteerResult] = useState<Record<string, any> | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listSaeLayers(behaviour.id)
      .then((list) => {
        setLayers(list);
        if (list.length > 0) setSelectedLayer(list[0].layer);
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [behaviour.id]);

  async function handleLoadLayer(layerNum: number) {
    setError(null);
    setSteerResult(null);
    setFeatureDetail(null);
    setSelectedFeature(null);
    setBusy(`Loading pretrained SAE for layer ${layerNum}…`);
    try {
      const data = await api.inspectSaeLayer(behaviour.id, layerNum, "T1");
      setLayerData(data);
      const feats = (data.features as FeatureRow[]) ?? [];
      if (feats.length > 0) {
        await handleSelectFeature(layerNum, feats[0].index);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function handleSelectFeature(layerNum: number, idx: number) {
    setSelectedFeature(idx);
    setSteerResult(null);
    setBusy(`Inspecting feature L${layerNum}.F${idx}…`);
    try {
      const detail = await api.getFeatureDetail(behaviour.id, layerNum, idx, "T1");
      setFeatureDetail(detail);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  async function handleSteer(scale: number) {
    if (selectedFeature === null) return;
    setError(null);
    setBusy(scale === 0 ? `Suppressing L${selectedLayer}.F${selectedFeature}…` : `Amplifying L${selectedLayer}.F${selectedFeature}…`);
    try {
      const res = await api.steerFeature(behaviour.id, selectedLayer, selectedFeature, scale, "T1");
      setSteerResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  }

  const quality = (featureDetail?.reconstruction_quality ?? layerData?.reconstruction_quality) as
    | {
        explained_variance: number;
        cosine_similarity: number;
        mse: number;
        l0_sparsity: number;
        d_sae: number;
        quality_status: "good" | "moderate" | "poor";
        warning: string | null;
      }
    | undefined;

  const features = (layerData?.features as FeatureRow[]) ?? [];

  return (
    <div>
      <div className="row-between" style={{ marginBottom: 12 }}>
        <div className="row">
          <h1 style={{ margin: 0 }}>Feature browser (pretrained SAEs)</h1>
          <EvidenceStamp level="observed" />
        </div>
        {layers.length > 0 && (
          <div className="row">
            <label className="row">
              <span className="muted">Layer:</span>
              <select
                value={selectedLayer}
                onChange={(e) => setSelectedLayer(Number(e.target.value))}
                disabled={Boolean(busy)}
              >
                {layers.map((l) => (
                  <option key={l.sae_id} value={l.layer}>
                    Layer {l.layer} ({l.sae_id})
                  </option>
                ))}
              </select>
            </label>
            <button
              className="btn btn-primary"
              onClick={() => handleLoadLayer(selectedLayer)}
              disabled={Boolean(busy)}
            >
              Load SAE features
            </button>
          </div>
        )}
      </div>

      {layers.length === 0 && (
        <div className="panel">
          <div className="empty-state">
            No pretrained SAE release is configured for model <span className="mono">{behaviour.model_id}</span>.
            Switch to <span className="mono">pythia-70m-deduped</span> to browse{" "}
            <span className="mono">pythia-70m-deduped-res-sm</span>.
          </div>
        </div>
      )}

      {error && (
        <div className="error-box" role="alert">
          <strong>SAE Error:</strong> <span className="mono">{error}</span>
        </div>
      )}

      {busy && (
        <div className="panel">
          <span className="mono">{busy}</span>
        </div>
      )}

      {quality && (
        <div
          className={quality.quality_status === "poor" ? "error-box" : "panel"}
          style={{ marginBottom: 16 }}
        >
          <div className="row-between">
            <strong>
              SAE reconstruction quality ({quality.quality_status.toUpperCase()})
            </strong>
            <span className="mono muted">
              explained_var={(quality.explained_variance * 100).toFixed(1)}% · cos_sim=
              {quality.cosine_similarity.toFixed(3)} · MSE={quality.mse.toFixed(4)} · L0=
              {quality.l0_sparsity.toFixed(1)} / {quality.d_sae}
            </span>
          </div>
          {quality.warning && <div style={{ marginTop: 6 }}>{quality.warning}</div>}
        </div>
      )}

      {layers.length > 0 && !layerData && !busy && (
        <div className="panel">
          <div className="empty-state">
            Choose a layer and click <strong>Load SAE features</strong> to inspect pretrained SAE features and
            reconstruction quality.
          </div>
        </div>
      )}

      {layerData && (
        <div className="map-split" style={{ gridTemplateColumns: "300px 1fr" }}>
          <div className="panel" style={{ maxHeight: 560, overflowY: "auto" }}>
            <h3>Top differential features (L{selectedLayer})</h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th className="num">Δ (Clean − Corr)</th>
                </tr>
              </thead>
              <tbody>
                {features.map((f) => (
                  <tr
                    key={f.index}
                    onClick={() => handleSelectFeature(selectedLayer, f.index)}
                    style={{
                      cursor: "pointer",
                      background:
                        selectedFeature === f.index ? "var(--surface)" : "transparent",
                    }}
                  >
                    <td className="mono">F{f.index}</td>
                    <td className={`num ${f.diff >= 0 ? "pos-text" : "neg-text"}`}>
                      {f.diff >= 0 ? "+" : ""}
                      {f.diff.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="panel">
            {!featureDetail ? (
              <div className="empty-state">Select a feature on the left to inspect its activations and promoted tokens.</div>
            ) : (
              <div>
                <div className="row-between" style={{ marginBottom: 12 }}>
                  <div className="row">
                    <h2 className="mono" style={{ margin: 0 }}>
                      L{featureDetail.layer}.F{featureDetail.index}
                    </h2>
                    <EvidenceStamp level="observed" />
                  </div>
                  <div className="row">
                    <button className="btn" onClick={() => handleSteer(0.0)} disabled={Boolean(busy)}>
                      Suppress (0×)
                    </button>
                    <button className="btn btn-primary" onClick={() => handleSteer(2.5)} disabled={Boolean(busy)}>
                      Amplify (2.5×)
                    </button>
                  </div>
                </div>

                {steerResult && (
                  <div className="panel" style={{ background: "var(--surface)", marginBottom: 12 }}>
                    <div className="row-between">
                      <div className="row">
                        <strong>Feature steering result (scale={steerResult.scale}×)</strong>
                        <EvidenceStamp level="tested" />
                      </div>
                      <span className="mono muted">run_id={steerResult.run_id}</span>
                    </div>
                    <div className="row" style={{ marginTop: 8, gap: 24 }}>
                      <span className="mono">Clean LD: {Number(steerResult.clean_metric).toFixed(3)}</span>
                      <span className="mono">Steered LD: {Number(steerResult.steered_metric).toFixed(3)}</span>
                      <span
                        className={`mono ${Number(steerResult.delta_logit_diff) >= 0 ? "pos-text" : "neg-text"}`}
                      >
                        Delta: {Number(steerResult.delta_logit_diff) >= 0 ? "+" : ""}
                        {Number(steerResult.delta_logit_diff).toFixed(4)}
                      </span>
                    </div>
                  </div>
                )}

                <h3>Top activating snippets (tokens shaded by strength)</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 16 }}>
                  {(featureDetail.top_snippets as Array<any>).map((snip, idx) => {
                    const maxAct = Math.max(1e-6, snip.max_activation);
                    return (
                      <div
                        key={idx}
                        style={{
                          padding: 8,
                          border: "1px solid var(--border)",
                          borderRadius: 4,
                          background: "var(--surface)",
                        }}
                      >
                        <div className="row-between muted mono" style={{ marginBottom: 4 }}>
                          <span>
                            {snip.pair_id} ({snip.side})
                          </span>
                          <span>max={snip.max_activation.toFixed(3)}</span>
                        </div>
                        <div className="mono" style={{ display: "flex", flexWrap: "wrap", gap: 2 }}>
                          {(snip.tokens as string[]).map((tok, ti) => {
                            const v = (snip.activations as number[])[ti] ?? 0;
                            const pct = Math.min(75, Math.round((Math.max(0, v) / maxAct) * 75));
                            return (
                              <span
                                key={ti}
                                title={`act=${v.toFixed(3)}`}
                                style={{
                                  padding: "1px 4px",
                                  borderRadius: 2,
                                  background:
                                    v > 0
                                      ? `color-mix(in srgb, var(--positive) ${pct}%, transparent)`
                                      : "transparent",
                                }}
                              >
                                {tok}
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>

                <h3>Tokens promoted by decoder vector</h3>
                <div className="row" style={{ gap: 6, marginBottom: 12 }}>
                  {(featureDetail.promoted_tokens as Array<{ token: string; weight: number }>).map((t, i) => (
                    <span key={i} className="chip">
                      <span>{JSON.stringify(t.token)}</span>
                      <span className="pos-text">+{t.weight.toFixed(2)}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
