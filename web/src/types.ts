export type EvidenceLevel = "observed" | "tested" | "verified";

export interface ModelSpec {
  id: string;
  display_name: string;
  hf_name: string;
  architecture: "sequential" | "parallel";
  n_layers: number;
  n_heads: number;
  d_model: number;
  d_head: number;
  d_mlp: number;
  parallel_attn_mlp: boolean;
  pretrained_sae_release?: string | null;
}

export interface PromptPair {
  id?: string;
  clean: string;
  corrupted: string;
}

export interface Behaviour {
  id: string;
  name: string;
  model_id: string;
  pairs_by_tier: Record<string, PromptPair[]>;
  clean_target: string;
  corrupted_target: string;
  metric: string;
  data_hash: string;
  created_at: string;
}

export interface GatePromptRow {
  pair_id: string;
  tier?: string;
  clean_prompt: string;
  corrupted_prompt: string;
  clean_logit_diff: number;
  corrupted_logit_diff: number;
  correct_sign: boolean;
}

export interface GateResult {
  run_id: string;
  behaviour_id: string;
  tier: string;
  passed: boolean;
  correct_sign_count: number;
  total_pairs: number;
  correct_sign_fraction: number;
  mean_logit_diff: number;
  mean_clean_logit_diff: number;
  mean_corrupted_logit_diff: number;
  per_prompt: GatePromptRow[];
  evidence_level: EvidenceLevel;
}

export interface ComponentRef {
  layer: number;
  kind: "head" | "mlp" | "resid_pre" | "resid_post" | "sae_feature";
  index: number | null;
}

export interface RunRecord {
  run_id: string;
  behaviour_id: string | null;
  run_type: string;
  model_id: string;
  status: string;
  evidence_level: EvidenceLevel;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
  artifact_path: string | null;
  data_hash: string;
  stale: boolean;
  created_at: string;
  completed_at: string | null;
  error: string | null;
}

export interface AttentionPatternResponse {
  layer: number;
  head: number;
  prompt: string;
  tokens: string[];
  pattern: number[][];
  evidence_level: EvidenceLevel;
}

export interface InterventionPromptRow {
  pair_id: string;
  clean_prompt: string;
  corrupted_prompt: string;
  clean: number;
  corrupted: number;
  before: number;
  after: number;
  change: number;
}

export interface InterventionResult {
  run_id: string;
  components: ComponentRef[];
  method: "patch" | "resample" | "zero";
  clean_metric: number;
  corrupted_metric: number;
  intervened_metric: number;
  recovery: number;
  random_baseline_p95: number | null;
  per_prompt: InterventionPromptRow[];
  evidence_level: EvidenceLevel;
}

export interface CircuitEdge {
  source: ComponentRef;
  target: ComponentRef;
  effect: number | null;
}

export interface CircuitRecord {
  id: string;
  behaviour_id: string;
  name: string;
  components: ComponentRef[];
  edges: CircuitEdge[];
  evidence_level: EvidenceLevel;
  verification: Record<string, unknown> | null;
  created_at: string;
}

export function componentLabel(c: ComponentRef): string {
  if (c.kind === "head") return `L${c.layer}.H${c.index}`;
  if (c.kind === "mlp") return `L${c.layer}.MLP`;
  return `L${c.layer}.${c.kind}`;
}
