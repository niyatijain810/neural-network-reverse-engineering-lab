import { useEffect, useState } from "react";
import { api } from "./api";
import { CircuitVerifyScreen } from "./screens/CircuitVerifyScreen";
import { ComponentMapScreen } from "./screens/ComponentMapScreen";
import { FeatureBrowserScreen } from "./screens/FeatureBrowserScreen";
import { PatchingLabScreen } from "./screens/PatchingLabScreen";
import { ReportScreen } from "./screens/ReportScreen";
import { SetupGateScreen } from "./screens/SetupGateScreen";
import type {
  Behaviour,
  CircuitRecord,
  ComponentRef,
  GateResult,
  InterventionResult,
  ModelSpec,
  RunRecord,
} from "./types";

type TabId = "setup" | "map" | "features" | "patch" | "circuit" | "report";

export function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [tab, setTab] = useState<TabId>("setup");
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [behaviours, setBehaviours] = useState<Behaviour[]>([]);
  const [activeBehaviour, setActiveBehaviour] = useState<Behaviour | null>(null);
  const [gateResult, setGateResult] = useState<GateResult | null>(null);
  const [mapRun, setMapRun] = useState<RunRecord | null>(null);
  const [selectedComponents, setSelectedComponents] = useState<ComponentRef[]>([]);
  const [lastIntervention, setLastIntervention] = useState<InterventionResult | null>(null);
  const [activeCircuit, setActiveCircuit] = useState<CircuitRecord | null>(null);
  const [colabMessage, setColabMessage] = useState("Colab is disconnected. Local analysis still works.");
  const [bootError, setBootError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    Promise.all([api.listModels(), api.listBehaviours(), api.getColabStatus().catch(() => null)])
      .then(([m, b, colab]) => {
        setModels(m);
        setBehaviours(b);
        if (b.length > 0) {
          setActiveBehaviour(b[0]);
        }
        if (colab?.message) {
          setColabMessage(colab.message);
        }
      })
      .catch((e) => setBootError(e instanceof Error ? e.message : String(e)));
  }, []);

  useEffect(() => {
    if (!activeBehaviour) return;
    api
      .listRuns(activeBehaviour.id)
      .then((runs) => {
        const latestGate = runs.find((r) => r.run_type === "gate" && r.status === "completed");
        if (latestGate) {
          const m = latestGate.metrics as Record<string, unknown>;
          setGateResult({
            run_id: latestGate.run_id,
            behaviour_id: activeBehaviour.id,
            tier: String(m.tier ?? "T1"),
            passed: Boolean(m.passed),
            correct_sign_count: Number(m.correct_sign_count ?? 0),
            total_pairs: Number(m.total_pairs ?? 0),
            correct_sign_fraction: Number(m.correct_sign_fraction ?? 0),
            mean_logit_diff: Number(m.mean_clean_logit_diff ?? 0),
            mean_clean_logit_diff: Number(m.mean_clean_logit_diff ?? 0),
            mean_corrupted_logit_diff: Number(m.mean_corrupted_logit_diff ?? 0),
            per_prompt: (m.per_prompt as GateResult["per_prompt"]) ?? [],
            evidence_level: latestGate.evidence_level,
          });
        } else {
          setGateResult(null);
        }
        const latestMap = runs.find(
          (r) => (r.run_type === "attribution" || r.run_type === "patching") && r.status === "completed",
        );
        setMapRun(latestMap ?? null);
      })
      .catch(() => {
        // ignore
      });
  }, [activeBehaviour]);

  const gatePassed = Boolean(gateResult?.passed);
  const activeModel = models.find((m) => m.id === activeBehaviour?.model_id) ?? models[0] ?? null;

  function togglePatchSelection(comp: ComponentRef) {
    setSelectedComponents((prev) => {
      const exists = prev.some((c) => c.layer === comp.layer && c.kind === comp.kind && c.index === comp.index);
      if (exists) {
        return prev.filter((c) => !(c.layer === comp.layer && c.kind === comp.kind && c.index === comp.index));
      }
      return [...prev, comp];
    });
  }

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="top-bar-left">
          <span className="brand">NN Reverse Engineering Lab</span>
          <span className="context-pill">
            Behaviour: <strong>{activeBehaviour ? activeBehaviour.name : "None selected"}</strong>
          </span>
          <span className="context-pill mono">
            Model: {activeBehaviour ? activeBehaviour.model_id : "—"}
          </span>
        </div>
        <div className="top-bar-right">
          <span className="colab-note">{colabMessage}</span>
          <button
            className="btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? "Dark mode" : "Light mode"}
          </button>
        </div>
      </header>

      <div className="workspace">
        <nav className="rail" aria-label="Lab workflow steps">
          <button
            className={`rail-btn ${tab === "setup" ? "active" : ""}`}
            onClick={() => setTab("setup")}
          >
            <span>1. Setup &amp; Gate</span>
          </button>
          <button
            className={`rail-btn ${tab === "map" ? "active" : ""}`}
            disabled={!gatePassed}
            onClick={() => setTab("map")}
          >
            <span>2. Component map</span>
            {!gatePassed && <span className="rail-lock-reason">Locked until Gate 0 passes</span>}
          </button>
          <button
            className={`rail-btn ${tab === "features" ? "active" : ""}`}
            disabled={!gatePassed}
            onClick={() => setTab("features")}
          >
            <span>↳ Feature browser</span>
            {!gatePassed && <span className="rail-lock-reason">Locked until Gate 0 passes</span>}
          </button>
          <button
            className={`rail-btn ${tab === "patch" ? "active" : ""}`}
            disabled={!gatePassed}
            onClick={() => setTab("patch")}
          >
            <span>3. Patching lab</span>
            {!gatePassed && <span className="rail-lock-reason">Locked until Gate 0 passes</span>}
          </button>
          <button
            className={`rail-btn ${tab === "circuit" ? "active" : ""}`}
            disabled={!gatePassed}
            onClick={() => setTab("circuit")}
          >
            <span>4. Circuit &amp; verify</span>
            {!gatePassed && <span className="rail-lock-reason">Locked until Gate 0 passes</span>}
          </button>
          <button
            className={`rail-btn ${tab === "report" ? "active" : ""}`}
            disabled={!gatePassed}
            onClick={() => setTab("report")}
          >
            <span>5. Report</span>
            {!gatePassed && <span className="rail-lock-reason">Locked until Gate 0 passes</span>}
          </button>
        </nav>

        <main className="main-pane">
          {bootError && (
            <div className="error-box" role="alert">
              Could not reach FastAPI server: <span className="mono">{bootError}</span>
            </div>
          )}

          {tab === "setup" && (
            <SetupGateScreen
              models={models}
              behaviours={behaviours}
              activeBehaviour={activeBehaviour}
              gateResult={gateResult}
              onSelectBehaviour={(b) => {
                setActiveBehaviour(b);
                setLastIntervention(null);
              }}
              onBehaviourCreated={(b) => {
                setBehaviours((prev) => [b, ...prev]);
                setActiveBehaviour(b);
                setGateResult(null);
                setMapRun(null);
                setLastIntervention(null);
              }}
              onGateCompleted={(g) => setGateResult(g)}
            />
          )}

          {tab === "map" && activeBehaviour && activeModel && (
            <ComponentMapScreen
              behaviour={activeBehaviour}
              model={activeModel}
              activeRun={mapRun}
              selectedForPatch={selectedComponents}
              onRunCompleted={(r) => setMapRun(r)}
              onTogglePatchSelection={togglePatchSelection}
              onTestComponent={(comp) => {
                setSelectedComponents([comp]);
                setTab("patch");
              }}
            />
          )}

          {tab === "features" && activeBehaviour && (
            <FeatureBrowserScreen behaviour={activeBehaviour} />
          )}

          {tab === "patch" && activeBehaviour && activeModel && (
            <PatchingLabScreen
              behaviour={activeBehaviour}
              model={activeModel}
              selectedComponents={selectedComponents}
              lastResult={lastIntervention}
              onChangeSelection={setSelectedComponents}
              onInterventionCompleted={(res) => setLastIntervention(res)}
              onSendToCircuit={(comps) => {
                setSelectedComponents(comps);
                setTab("circuit");
              }}
            />
          )}

          {tab === "circuit" && activeBehaviour && activeModel && (
            <CircuitVerifyScreen
              behaviour={activeBehaviour}
              model={activeModel}
              selectedComponents={selectedComponents}
              activeCircuit={activeCircuit}
              onSelectionChanged={(comps) => setSelectedComponents(comps)}
              onCircuitUpdated={(c) => setActiveCircuit(c)}
              onOpenReport={() => setTab("report")}
            />
          )}

          {tab === "report" && <ReportScreen activeCircuit={activeCircuit} />}
        </main>
      </div>
    </div>
  );
}
