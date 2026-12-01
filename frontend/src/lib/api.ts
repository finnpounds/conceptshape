import { API_BASE } from "./config";
import type { AlignData } from "@/store/explorer";

export { API_BASE };

export interface LensPrediction {
  token: string;
  prob: number;
}

export interface AnalyzeResponse {
  tokens: string[];
  n_layers: number;
  trajectories: { token: string; positions: number[][] }[];
  attention: { layer: number; head: number; weights: number[][] }[];
  explained_variance: number[];
  projection_method: string;
  model_name: string;
  // [n_layers+1][n_tokens][k] top-k next-token guesses per layer/position.
  logit_lens: LensPrediction[][][];
}

export interface AnchorAnalyzeResponse {
  tokens: string[];
  n_layers: number;
  model_name: string;
  anchors: string[];
  trajectories: { token: string; positions: number[][] }[];
  anchor_markers: { label: string; positions: number[][] }[];
  distances: number[][][]; // [token][layer][anchor]
  explained_variance: number[];
}

export interface CompareResponse {
  models: {
    model_name: string;
    tokens: string[];
    n_layers: number;
    trajectories: { token: string; positions: number[][] }[];
  }[];
  pairwise: Record<string, {
    fractions: number[];
    cka: number[];
    procrustes: number[];
    cka_null?: number[];  // chance level: 95th-pct CKA with rows shuffled
    n_samples?: number;   // aligned words the metrics were computed on
  }>;
  anchors: string[];
  explained_variance: number[];
}

export interface ProbeResponse {
  probes: {
    label: string;
    category: string;
    positions: number[][];
    uncertainty: number;
  }[];
  anchor_markers: { label: string; positions: number[][] }[];
  reconstruction_errors: { n_anchors: number; error: number }[];
  explained_variance: number[];
  n_layers: number;
}

export interface ModelsInfo {
  supported: string[];
  loaded: string[];
}

export interface ModelInfo {
  model_name: string;
  n_layers: number;
  d_model: number;
  n_heads: number;
}

export async function analyzeText(
  text: string,
  method: "pca" | "umap" = "pca"
): Promise<AnalyzeResponse> {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, method }),
  });
  if (!res.ok) throw new Error(`Analysis failed: ${await res.text()}`);
  return res.json();
}

export async function analyzeAnchors(
  text: string,
  anchors: string[]
): Promise<AnchorAnalyzeResponse> {
  const res = await fetch(`${API_BASE}/anchor-analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, anchors }),
  });
  if (!res.ok) throw new Error(`Anchor analysis failed: ${await res.text()}`);
  return res.json();
}

export async function runComparison(
  text: string,
  models: string[],
  anchors: string[]
): Promise<CompareResponse> {
  const res = await fetch(`${API_BASE}/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, models, anchors }),
  });
  if (!res.ok) throw new Error(`Comparison failed: ${await res.text()}`);
  return res.json();
}

export async function probeConceptsAPI(
  anchors: string[],
  probes: string[],
  model = "pythia-70m"
): Promise<ProbeResponse> {
  const res = await fetch(`${API_BASE}/probe`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ anchors, probes, model }),
  });
  if (!res.ok) throw new Error(`Probe failed: ${await res.text()}`);
  return res.json();
}

export interface BatchLineResult {
  line_index: number;
  text: string;
  tokens: string[];
  trajectories: { token: string; positions: number[][] }[];
}

export interface AnalyzeBatchResponse {
  results: BatchLineResult[];
  n_layers: number;
  explained_variance: number[];
  model_name: string;
}

export async function analyzeBatch(
  lines: string[],
  method: "pca" | "umap" = "pca"
): Promise<AnalyzeBatchResponse> {
  const res = await fetch(`${API_BASE}/analyze-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lines, method }),
  });
  if (!res.ok) throw new Error(`Batch analysis failed: ${await res.text()}`);
  return res.json();
}

export interface PersistenceFeatureAPI {
  dimension: number;
  birth: number;
  death: number;
  persistence: number;
}

export interface TextShapeResponse {
  label: string;
  n_tokens_total: number;
  n_points_sampled: number;
  point_cloud_3d: number[][];
  persistence_diagram: PersistenceFeatureAPI[];
  n_components: number;
  n_loops: number;
  explained_variance: number[];
}

export interface CorpusCompareResponse {
  shapes: TextShapeResponse[];
  distance_matrix: number[][];
  labels: string[];
  metric: string;
}

export async function analyzeTextShape(
  text: string,
  label = "",
  layer = -1,
  maxPoints = 2000
): Promise<TextShapeResponse> {
  const res = await fetch(`${API_BASE}/text-shape`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, label, layer, max_points: maxPoints }),
  });
  if (!res.ok) throw new Error(`Shape analysis failed: ${await res.text()}`);
  return res.json();
}

export async function compareShapes(
  texts: string[],
  labels: string[],
  layer = -1,
  maxPoints = 2000,
  metric = "wasserstein"
): Promise<CorpusCompareResponse> {
  const res = await fetch(`${API_BASE}/compare-shapes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts, labels, layer, max_points: maxPoints, metric }),
  });
  if (!res.ok) throw new Error(`Shape comparison failed: ${await res.text()}`);
  return res.json();
}

export interface SteerResponse {
  tokens: string[];
  n_layers: number;
  layer: number;
  strength: number;
  original_trajectories: { token: string; positions: number[][] }[];
  steered_trajectories: { token: string; positions: number[][] }[];
  generation_original: string;
  generation_steered: string;
  explained_variance: number[];
  model_name: string;
}

export async function steerConcepts(
  text: string,
  positive: string,
  negative: string,
  layer: number,
  strength: number,
  nGenerate = 14,
): Promise<SteerResponse> {
  const res = await fetch(`${API_BASE}/steer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      positive,
      negative,
      layer,
      strength,
      n_generate: nGenerate,
    }),
  });
  if (!res.ok) throw new Error(`Steering failed: ${await res.text()}`);
  return res.json();
}

// Plato's Key — one rotation + scale from a donor model into a recipient's space.
export interface AlignResponse {
  model_a: string;
  model_b: string;
  n_layers_a: number;
  n_layers_b: number;
  d_a: number;
  d_b: number;
  words: {
    word: string;
    novel: boolean;
    b: number[][];
    aligned: number[][];
    random: number[][];
    correct: boolean[];
    match: number[];
  }[];
  steps: {
    fraction: number;
    layer_a: number;
    layer_b: number;
    acc: number;
    acc_novel: number | null;
    acc_random: number;
    acc_shuffled: number;
    cos: number;
    scale: number;
  }[];
  chance: number;
  n_fit_words: number;
  n_fit_sentences: number;
  n_novel: number;
  best_step: number;
  dims: { k: number; acc: number }[];
  heat_aligned: number[][][];
  heat_random: number[][][];
  explained_variance: number[][];
}

export async function alignModels(
  text: string,
  modelA: string,
  modelB: string,
): Promise<AlignResponse> {
  const res = await fetch(`${API_BASE}/align`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, model_a: modelA, model_b: modelB }),
  });
  if (!res.ok) throw new Error(`Alignment failed: ${await res.text()}`);
  return res.json();
}

/** Response → store shape. Shared by the live call and the gallery replay. */
export function toAlignData(d: AlignResponse): AlignData {
  return {
    modelA: d.model_a,
    modelB: d.model_b,
    nLayersA: d.n_layers_a,
    nLayersB: d.n_layers_b,
    dA: d.d_a,
    dB: d.d_b,
    words: d.words,
    steps: d.steps.map((s) => ({
      fraction: s.fraction,
      layerA: s.layer_a,
      layerB: s.layer_b,
      acc: s.acc,
      accNovel: s.acc_novel,
      accRandom: s.acc_random,
      accShuffled: s.acc_shuffled,
      cos: s.cos,
      scale: s.scale,
    })),
    chance: d.chance,
    nFitWords: d.n_fit_words,
    nFitSentences: d.n_fit_sentences,
    nNovel: d.n_novel,
    bestStep: d.best_step,
    dims: d.dims,
    heatAligned: d.heat_aligned,
    heatRandom: d.heat_random,
    explainedVariance: d.explained_variance,
  };
}

export async function getModelsInfo(): Promise<ModelsInfo> {
  const res = await fetch(`${API_BASE}/models`);
  if (!res.ok) throw new Error("Failed to get models info");
  return res.json();
}

export async function getModelInfo(): Promise<ModelInfo> {
  const res = await fetch(`${API_BASE}/model-info`);
  if (!res.ok) throw new Error("Failed to get model info");
  return res.json();
}
