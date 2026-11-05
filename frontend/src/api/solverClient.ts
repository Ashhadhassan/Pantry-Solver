/**
 * REST Client wrapper communicating with FastAPI backend.
 * Implements Section 1.1 and Section 5 of the System Implementation Document.
 */

import {
  HealthResponse,
  AutocompleteResponse,
  RecommendationRequest,
  RecommendationResponse,
  EvaluationSummaryResponse,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api/v1";

class SolverApiClient {
  private async request<T>(endpoint: string, options?: RequestInit): Promise<T> {
    const url = `${API_BASE}${endpoint}`;
    const response = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
      },
      ...options,
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`API error [${response.status}]: ${errorText || response.statusText}`);
    }

    return response.json() as Promise<T>;
  }

  /** GET /api/v1/health */
  async checkHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>("/health");
  }

  /** GET /api/v1/ingredients/autocomplete */
  async autocompleteIngredients(q: string, limit: number = 15): Promise<AutocompleteResponse> {
    const params = new URLSearchParams({ q, limit: limit.toString() });
    return this.request<AutocompleteResponse>(`/ingredients/autocomplete?${params}`);
  }

  /** POST /api/v1/recommend */
  async getRecommendations(payload: RecommendationRequest): Promise<RecommendationResponse> {
    return this.request<RecommendationResponse>("/recommend", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  /** GET /api/v1/evaluation/summary */
  async getEvaluationSummary(): Promise<EvaluationSummaryResponse> {
    return this.request<EvaluationSummaryResponse>("/evaluation/summary");
  }
}

export const solverClient = new SolverApiClient();
