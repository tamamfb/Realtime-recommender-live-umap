export type ActionType = "click" | "like" | "skip";
export type BanditMode = "linucb" | "thompson";
export type RetrieverBackend = "faiss" | "qdrant";

export interface ClusterInfo {
  cluster_id: number;
  name: string;
  color_hex: string;
  count: number;
}

export interface DomainSummary {
  domain_id: string;
  display_name: string;
  description: string;
  num_items: number;
  embedding_dim: number;
  clusters: ClusterInfo[];
  umap_bin_url: string;
}

export interface DomainsResponse {
  domains: DomainSummary[];
  default_retriever: RetrieverBackend;
  qdrant_ready: boolean;
  session_store: string;
}

export interface RecommendedItem {
  item_id: number;
  external_id: string;
  title: string;
  subtitle: string;
  primary_category: string;
  cluster_id: number;
  tags: string[];
  popularity_score: number;
  umap_xy: [number, number];
  score: number;
  exploit_score: number;
  explore_bonus: number;
  badge: "exploit" | "explore";
}

export interface TrajectoryPoint {
  x: number;
  y: number;
  step: number;
  item_id: number;
  action: ActionType | string;
}

export interface UserStateResponse {
  umap_xy: [number, number];
  trajectory: TrajectoryPoint[];
  num_interactions: number;
  bandit_updates: number;
}

export interface LatencyTelemetry {
  store_ms: number;
  user_tower_ms: number;
  umap_ms: number;
  ann_ms: number;
  bandit_ms: number;
  hydration_ms: number;
  total_ms: number;
  retriever_backend: string;
  bandit_mode: string;
}

export interface RecommendationResponse {
  domain: string;
  session_id: string;
  recommendations: RecommendedItem[];
  candidates_xy: [number, number][];
  user_state: UserStateResponse;
  telemetry: LatencyTelemetry;
}

export interface TimedRecommendationResponse {
  data: RecommendationResponse;
  e2eMs: number;
}

export interface ItemDetailResponse {
  item_id: number;
  external_id: string;
  title: string;
  subtitle: string;
  primary_category: string;
  cluster_id: number;
  tags: string[];
  popularity_score: number;
  umap_xy: [number, number];
}
