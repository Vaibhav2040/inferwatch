export type Percentiles = { p50: number | null; p95: number | null; p99: number | null };

export type SeriesPoint = Percentiles & { t: number; rps_user: number; rps_simulator: number };

export type Drift = {
  status: "warming_up" | "stable" | "warning" | "drift";
  window_size: number;
  window_capacity: number;
  prediction_psi: number | null;
  length_psi: number | null;
  oov_rate?: number;
  labels: string[];
  length_bins: number[];
  reference: { prediction: number[]; length: number[]; oov_rate: number };
  live: { prediction: number[]; length: number[] } | null;
};

export type Stats = {
  now: number;
  uptime_seconds: number;
  totals: { predictions: number; errors: number };
  throughput_rps_1m: number;
  latency_ms_1m: Percentiles;
  series: SeriesPoint[];
  drift: Drift;
  drift_history: { t: number; prediction_psi: number; length_psi: number; oov_rate: number }[];
  recent: {
    t: number;
    source: "user" | "simulator";
    tokens: number;
    label: string;
    confidence: number;
    latency_ms: number;
  }[];
  simulator: { mode: "normal" | "drift" | "off"; rps: number; drift_seconds_left: number | null };
};

export type ModelInfo = {
  version: string;
  labels: string[];
  runtime: string;
  metrics: {
    data_source?: string;
    n_train?: number;
    n_test?: number;
    accuracy?: number;
    weighted_f1?: number;
    macro_f1?: number;
    macro_auc_roc?: number;
    per_class_f1?: Record<string, number>;
    model_mb?: number;
  };
};

export type PredictResponse = {
  model_version: string;
  latency_ms: number;
  predictions: {
    text: string;
    label: string;
    confidence: number;
    probabilities: Record<string, number>;
    low_information: boolean;
  }[];
};

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : body.detail?.[0]?.msg;
    throw new Error(detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  stats: () => fetch("/api/stats", { cache: "no-store" }).then(json<Stats>),
  model: () => fetch("/api/model").then(json<ModelInfo>),
  predict: (texts: string[]) =>
    fetch("/api/predict", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ texts }),
    }).then(json<PredictResponse>),
  simulator: (mode: "normal" | "drift") =>
    fetch("/api/simulator", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ mode }),
    }).then(json<Stats["simulator"]>),
};
