// Types for the API responses, and one hook to load them.
import { useCallback, useEffect, useState } from "react";

export interface Run {
  id: string;
  created_at: string;
  status: "running" | "done" | "incomplete" | "failed";
  is_demo: boolean;
  is_baseline?: boolean;
  dataset: string;
  prompt: string;
  judge_id: string;
  models: Record<string, string>;
}

export interface Interval {
  mean: number;
  low: number;
  high: number;
  n: number;
}

export interface Summary {
  model: string;
  model_id: string;
  questions: number;
  answered: number;
  score_errors: number;
  metrics: Record<string, Interval>;
  latency_p50_s: number | null;
  latency_p95_s: number | null;
  tokens_per_s: number | null;
  cost_per_1k_usd: number | null;
}

export interface Comparison extends Interval {
  leader: string;
  other: string;
  too_close: boolean;
}

export interface Report {
  run: Run;
  summaries: Summary[];
  recommendation: {
    model: string | null;
    reason: string;
    comparisons: Comparison[];
    excluded: string[];
  };
}

export interface Score {
  metric: string;
  value: number | null;
  reason: string | null;
  error: string | null;
}

export interface Case {
  model: string;
  question_id: string;
  question: string;
  reference: string;
  answer: string | null;
  error: string | null;
  cached: boolean;
  latency_s: number | null;
  contexts: { id: string; text: string }[];
  gold_chunks: string[];
  scores: Score[];
}

export interface CompareRow {
  metric: string;
  kind: "absolute" | "relative";
  limit: number;
  n: number;
  baseline: number | null;
  current: number | null;
  worsening: number | null;
  status: "ok" | "worse" | "too few";
}

export interface CompareResult {
  passed: boolean;
  models: { model: string; current_id: string; baseline_id: string; metrics: CompareRow[] }[];
}

export interface AppConfig {
  datasets: { name: string; prompts: string[] }[];
  models: {
    name: string;
    model_id: string;
    ready: boolean;
    key_name: string | null;
    is_mock: boolean;
    is_judge_only: boolean;
  }[];
  default_models: string[];
  default_judge: string;
}

export const METRICS: Record<string, { label: string; higherIsBetter: boolean }> = {
  accuracy: { label: "Accuracy", higherIsBetter: true },
  relevance: { label: "Relevance", higherIsBetter: true },
  faithfulness: { label: "Faithfulness", higherIsBetter: true },
  hallucination_rate: { label: "Hallucination rate", higherIsBetter: false },
  retrieval_recall: { label: "Retrieval recall@3", higherIsBetter: true },
  retrieval_mrr: { label: "Retrieval MRR", higherIsBetter: true },
  latency_p95_s: { label: "p95 latency (s)", higherIsBetter: false },
  cost_per_1k_usd: { label: "USD per 1,000 answers", higherIsBetter: false },
};

export async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, body === undefined ? undefined : {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Cannot reach the API. Is `evallab serve` running?");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : `The API returned an error (${response.status}).`);
  }
  return data as T;
}

export interface Loaded<T> {
  data: T | null;
  error: string | null;
  reload: () => void;
}

/** Loads a path. Pass null to load nothing. */
export function useApi<T>(path: string | null): Loaded<T> {
  const [state, setState] = useState<{ path: string | null; data: T | null; error: string | null }>({
    path: null, data: null, error: null,
  });
  const [version, setVersion] = useState(0);
  const reload = useCallback(() => setVersion((v) => v + 1), []);

  useEffect(() => {
    if (!path) return;
    let current = true; // ignore a slow answer for a path we have left
    request<T>(path)
      .then((data) => current && setState({ path, data, error: null }))
      .catch((error: Error) => current && setState({ path, data: null, error: error.message }));
    return () => {
      current = false;
    };
  }, [path, version]);

  const fresh = state.path === path;
  return { data: fresh ? state.data : null, error: fresh ? state.error : null, reload };
}
