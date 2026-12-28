import type {
  AttentionPatternResponse,
  Behaviour,
  CircuitEdge,
  CircuitRecord,
  ComponentRef,
  GateResult,
  InterventionResult,
  ModelSpec,
  PromptPair,
  RunRecord,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getColabStatus: () =>
    req<{ connected: boolean; message: string; sync_dir: string | null; scripts: string[] }>(
      "/colab/status",
    ),
  searchCircuit: (behaviourId: string, seed = 42) =>
    req<Record<string, unknown>>(
      `/behaviours/${behaviourId}/circuit-search?seed=${seed}&prune_for_minimality=true`,
      { method: "POST" },
    ),
  listModels: () => req<ModelSpec[]>("/models"),
  listPresets: () =>
    req<
      Array<{
        id: string;
        name: string;
        model_id: string;
        clean_target: string;
        corrupted_target: string;
        metric: string;
        pairs_by_tier: Record<string, PromptPair[]>;
      }>
    >("/behaviours/presets"),
  listBehaviours: () => req<Behaviour[]>("/behaviours"),
  createBehaviour: (body: {
    name: string;
    model_id: string;
    pairs_by_tier: Record<string, PromptPair[]>;
    clean_target: string;
    corrupted_target: string;
    metric: "logit_diff";
  }) => req<Behaviour>("/behaviours", { method: "POST", body: JSON.stringify(body) }),
  runGate: (behaviourId: string, tier = "T1") =>
    req<GateResult>(`/behaviours/${behaviourId}/gate?tier=${encodeURIComponent(tier)}`, {
      method: "POST",
    }),
  listRuns: (behaviourId: string) => req<RunRecord[]>(`/behaviours/${behaviourId}/runs`),
  startRun: (body: {
    behaviour_id: string;
    run_type: "attribution" | "patching" | "path_patching" | "verification";
    seed?: number;
    config?: Record<string, unknown>;
  }) => req<RunRecord>("/runs", { method: "POST", body: JSON.stringify(body) }),
  getRun: (runId: string) => req<RunRecord>(`/runs/${runId}`),
  cancelRun: (runId: string) =>
    req<{ run_id: string; status: string }>(`/runs/${runId}/cancel`, { method: "POST" }),
  streamRunEvents: (
    runId: string,
    onProgress: (ev: { step?: string; done?: number; total?: number; status: string; error?: string }) => void,
  ): (() => void) => {
    const es = new EventSource(`${API_BASE}/runs/${runId}/events`);
    es.addEventListener("progress", (evt) => {
      try {
        const data = JSON.parse((evt as MessageEvent).data);
        onProgress(data);
        if (data.status === "completed" || data.status === "failed" || data.status === "cancelled") {
          es.close();
        }
      } catch {
        // ignore malformed event
      }
    });
    es.onerror = () => {
      es.close();
    };
    return () => es.close();
  },
  getAttentionPattern: (behaviourId: string, layer: number, head: number, tier = "T1", pairIndex = 0) =>
    req<AttentionPatternResponse>(
      `/behaviours/${behaviourId}/attention/${layer}/${head}?tier=${encodeURIComponent(tier)}&pair_index=${pairIndex}`,
    ),
  runIntervention: (body: {
    behaviour_id: string;
    components: ComponentRef[];
    method: "patch" | "resample" | "zero";
    positions: "all" | "last" | number[];
    tier?: string;
    seed?: number;
    n_random_baseline?: number;
  }) => req<InterventionResult>("/interventions", { method: "POST", body: JSON.stringify(body) }),
  listCircuits: (behaviourId: string) => req<CircuitRecord[]>(`/behaviours/${behaviourId}/circuits`),
  createCircuit: (body: {
    behaviour_id: string;
    name: string;
    components: ComponentRef[];
    edges: CircuitEdge[];
  }) => req<CircuitRecord>("/circuits", { method: "POST", body: JSON.stringify(body) }),
  traceCircuit: (circuitId: string, tier = "T1") =>
    req<CircuitRecord>(`/circuits/${circuitId}/trace?tier=${encodeURIComponent(tier)}`, {
      method: "POST",
    }),
  verifyCircuit: (circuitId: string) =>
    req<Record<string, unknown>>(`/circuits/${circuitId}/verify`, { method: "POST" }),
  exportCircuitReport: async (circuitId: string): Promise<string> => {
    const res = await fetch(`${API_BASE}/circuits/${circuitId}/report`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.text();
  },
  listSaeLayers: (behaviourId: string) =>
    req<Array<{ layer: number; sae_id: string; hook_name: string; release: string; repo_id: string }>>(
      `/behaviours/${behaviourId}/sae/layers`,
    ),
  inspectSaeLayer: (behaviourId: string, layer: number, tier = "T1") =>
    req<Record<string, unknown>>(
      `/behaviours/${behaviourId}/sae/${layer}?tier=${encodeURIComponent(tier)}`,
    ),
  getFeatureDetail: (behaviourId: string, layer: number, index: number, tier = "T1") =>
    req<Record<string, unknown>>(
      `/features/${layer}/${index}?behaviour_id=${encodeURIComponent(behaviourId)}&tier=${encodeURIComponent(tier)}`,
    ),
  steerFeature: (behaviourId: string, layer: number, index: number, scale: number, tier = "T1") =>
    req<Record<string, unknown>>(
      `/features/${layer}/${index}/steer?behaviour_id=${encodeURIComponent(behaviourId)}&scale=${scale}&tier=${encodeURIComponent(tier)}`,
      { method: "POST" },
    ),
};
