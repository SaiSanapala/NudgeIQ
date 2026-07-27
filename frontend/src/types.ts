export type Status =
  | "healthy"
  | "ready"
  | "completed"
  | "active"
  | "warning"
  | "degraded"
  | "critical"
  | "failed"
  | "unavailable"
  | "insufficient_data"
  | "pending"
  | "unknown";

export interface ApiErrorShape {
  detail: unknown;
  request_id?: string;
}

export interface Overview {
  project: string;
  purpose: string;
  environment: string;
  demo_mode: boolean;
  evidence_type: string;
  certification: string;
  generated_at: string;
  services: Record<string, { status: Status | string }>;
  active_retrieval_configuration: string | null;
  latest_model: string | null;
  latest_model_family: string | null;
  latest_targeting_policy: string | null;
  active_experiment_count: number;
  open_alert_count: number;
  recent_monitoring: Record<string, unknown> | null;
  recent_replay: Record<string, unknown> | null;
  recent_pipeline: Record<string, unknown> | null;
}

export interface Page<T> {
  items: T[];
  page: number;
  page_size: number;
  total: number;
}

export interface DemoUser {
  user_id: string;
  label: string;
  segment: string;
  total_interactions: number;
  evidence_type: string;
}

export interface DemoItem {
  item_id: string;
  label: string;
  category_id: string | null;
  price: number | null;
  evidence_type: string;
}

export interface Recommendation {
  item_id: string;
  rank: number;
  score: number;
  score_is_probability: false;
  provenance: {
    retrieval_sources?: string[];
    source_ranks?: Record<string, number>;
    source_scores?: Record<string, number>;
    source_model_versions?: Record<string, string>;
    popularity_band?: string;
    fallback?: boolean;
  };
}

export interface RecommendationResponse {
  recommendation_request_id: string;
  user_id: string;
  experiment_id: string | null;
  variant_id: string | null;
  assignment_id: string | null;
  retrieval_configuration_id: string;
  ranking_model_version_id: string | null;
  uplift_model_version_id: string | null;
  targeting_policy_version_id: string | null;
  promotion: Record<string, unknown>;
  recommendations: Recommendation[];
  generated_at: string;
  latency_ms: number;
  cache_status: string;
  fallback_reason: string | null;
  fallback: { used: boolean; reason: string | null };
}
