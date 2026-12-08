import type {
  ActionType,
  BanditMode,
  DomainsResponse,
  ItemDetailResponse,
  RecommendationResponse,
  RetrieverBackend,
  TimedRecommendationResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!resp.ok) {
    const detail = await resp.text().catch(() => resp.statusText);
    throw new Error(`API ${resp.status}: ${detail}`);
  }
  return (await resp.json()) as T;
}

export async function fetchDomains(): Promise<DomainsResponse> {
  return requestJson<DomainsResponse>("/api/v1/domains");
}

export async function initSession(params: {
  domain: string;
  session_id?: string;
  category_filter?: string | null;
  retriever_backend?: RetrieverBackend;
}): Promise<TimedRecommendationResponse> {
  const t0 = performance.now();
  const data = await requestJson<RecommendationResponse>("/api/v1/session/init", {
    method: "POST",
    body: JSON.stringify(params),
  });
  return { data, e2eMs: performance.now() - t0 };
}

export async function sendInteraction(params: {
  domain: string;
  session_id: string;
  item_id: number;
  action: ActionType;
  alpha: number;
  bandit_mode: BanditMode;
  retriever_backend: RetrieverBackend;
  category_filter: string | null;
}): Promise<TimedRecommendationResponse> {
  const t0 = performance.now();
  const data = await requestJson<RecommendationResponse>("/api/v1/interact", {
    method: "POST",
    body: JSON.stringify(params),
  });
  return { data, e2eMs: performance.now() - t0 };
}

export async function rerankSession(params: {
  domain: string;
  session_id: string;
  alpha: number;
  bandit_mode: BanditMode;
  retriever_backend: RetrieverBackend;
  category_filter: string | null;
}): Promise<TimedRecommendationResponse> {
  const t0 = performance.now();
  const data = await requestJson<RecommendationResponse>("/api/v1/rerank", {
    method: "POST",
    body: JSON.stringify(params),
  });
  return { data, e2eMs: performance.now() - t0 };
}

export async function fetchItemDetail(
  domain: string,
  itemId: number,
  signal?: AbortSignal
): Promise<ItemDetailResponse> {
  return requestJson<ItemDetailResponse>(`/api/v1/item/${domain}/${itemId}`, { signal });
}
