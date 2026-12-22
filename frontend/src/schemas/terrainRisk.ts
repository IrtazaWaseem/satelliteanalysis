import { z } from "zod";

const API_URL_STORAGE_KEY = "satellite_analysis_api_base_url";
const DEFAULT_API_URL = (
  import.meta.env.VITE_API_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

const REQUEST_TIMEOUT_MS = 180_000;
const HEALTH_TIMEOUT_MS = 15_000;

function normalizeUrl(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  const scheme = /^(localhost|127\.)/i.test(trimmed) ? "http://" : "https://";
  try {
    const parsed = new URL(/^https?:\/\//i.test(trimmed) ? trimmed : scheme + trimmed);
    return parsed.origin;
  } catch {
    return "";
  }
}

export function getApiBaseUrl(): string {
  if (typeof window === "undefined") {
    return DEFAULT_API_URL;
  }
  try {
    const saved = window.localStorage.getItem(API_URL_STORAGE_KEY);
    return (saved && normalizeUrl(saved)) || DEFAULT_API_URL;
  } catch {
    return DEFAULT_API_URL;
  }
}

export function setApiBaseUrl(rawUrl: string): string {
  const normalized = normalizeUrl(rawUrl) || DEFAULT_API_URL;
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(API_URL_STORAGE_KEY, normalized);
    } catch {
      // Ignore storage quota / privacy-mode errors.
    }
  }
  return normalized;
}

export function resetApiBaseUrl(): string {
  if (typeof window !== "undefined") {
    try {
      window.localStorage.removeItem(API_URL_STORAGE_KEY);
    } catch {
      // Ignore storage errors.
    }
  }
  return DEFAULT_API_URL;
}

function buildHeaders(extra?: Record<string, string>): Record<string, string> {
  return {
    "ngrok-skip-browser-warning": "1",
    ...extra,
  };
}

function parseSchema<T>(schema: z.ZodType<T>, raw: unknown, label: string): T {
  const result = schema.safeParse(raw);
  if (!result.success) {
    throw new Error(`Received an unexpected ${label} response from the backend.`);
  }
  return result.data;
}

async function parseErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const errorBody: unknown = await res.json();
    if (
      typeof errorBody === "object" &&
      errorBody !== null &&
      "detail" in errorBody
    ) {
      if (typeof errorBody.detail === "string") {
        return errorBody.detail;
      }
      if (Array.isArray(errorBody.detail) && errorBody.detail.length > 0) {
        const first = errorBody.detail[0] as { msg?: string };
        if (typeof first?.msg === "string") {
          return first.msg;
        }
      }
    }
  } catch {
    // Keep fallback if response body is not JSON.
  }
  return `${fallback} (${res.status}).`;
}

export const CvMetricsSchema = z.object({
  water_pct: z.number().min(0).max(100),
  vegetation_pct: z.number().min(0).max(100),
  edge_density: z.number().min(0).max(1),
  sobel_magnitude_mean: z.number().min(0),
  vertical_texture_gradient: z.number().min(0).max(100),
});

export const CvVisualStagesSchema = z.object({
  water_mask: z.string().startsWith("data:image/png;base64,"),
  vegetation_mask: z.string().startsWith("data:image/png;base64,"),
  sharpened: z.string().startsWith("data:image/png;base64,"),
  sobel_magnitude: z.string().startsWith("data:image/png;base64,"),
  canny_edges: z.string().startsWith("data:image/png;base64,"),
  perspective_warped: z.string().startsWith("data:image/png;base64,"),
});

export const LandCoverPredictionSchema = z.object({
  predicted_class: z.string().min(1),
  confidence: z.number().min(0).max(1),
  top_k: z.array(
    z.object({
      label: z.string().min(1),
      probability: z.number().min(0).max(1),
    })
  ),
});

export const VitVerificationSchema = z.object({
  model_name: z.string().min(1),
  top_label: z.string().min(1),
  confidence: z.number().min(0).max(1),
  status: z.string().min(1),
});

export const ReportSectionsSchema = z.object({
  executive_summary: z.string().min(1),
  land_cover_notes: z.string().min(1),
  water_and_roads: z.string().min(1),
  risk_advisory: z.string().min(1),
});

export const GeospatialReportResponseSchema = z.object({
  blip_caption: z.string().min(1),
  vit_verification: VitVerificationSchema,
  llm_model_used: z.string().min(1),
  generation_mode: z.string().min(1),
  tone: z.string().min(1),
  focus_area: z.string().min(1),
  sections: ReportSectionsSchema,
});

export const TerrainAnalysisResponseSchema = z.object({
  land_cover: LandCoverPredictionSchema,
  cv_metrics: CvMetricsSchema,
  cv_visuals: CvVisualStagesSchema,
  intelligence_report: GeospatialReportResponseSchema,
});

export type CvMetrics = z.infer<typeof CvMetricsSchema>;
export type CvVisualStages = z.infer<typeof CvVisualStagesSchema>;
export type LandCoverPrediction = z.infer<typeof LandCoverPredictionSchema>;
export type VitVerification = z.infer<typeof VitVerificationSchema>;
export type ReportSections = z.infer<typeof ReportSectionsSchema>;
export type GeospatialReportResponse = z.infer<
  typeof GeospatialReportResponseSchema
>;
export type TerrainAnalysisResponse = z.infer<
  typeof TerrainAnalysisResponseSchema
>;

export const HealthCheckResultSchema = z.object({
  status: z.string().min(1),
  llm_provider: z.string().optional(),
  gemini_model: z.string().optional(),
  gemini_configured: z.boolean().optional(),
  hf_vision: z.boolean().optional(),
  vit_verify: z.boolean().optional(),
});

export type HealthCheckResult = z.infer<typeof HealthCheckResultSchema>;

export async function checkBackendHealth(
  customUrl?: string
): Promise<HealthCheckResult> {
  const baseUrl = customUrl ? normalizeUrl(customUrl) : getApiBaseUrl();
  if (!baseUrl) {
    throw new Error("Invalid backend API URL.");
  }
  const res = await fetch(`${baseUrl}/health`, {
    method: "GET",
    headers: buildHeaders(),
    signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
  });
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status}).`);
  }
  const rawJson: unknown = await res.json();
  return parseSchema(HealthCheckResultSchema, rawJson, "health check");
}

export async function analyzeTerrainImage(
  file: File
): Promise<TerrainAnalysisResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${getApiBaseUrl()}/api/v1/analyze`, {
    method: "POST",
    headers: buildHeaders(),
    body: formData,
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, "Analysis request failed"));
  }

  const rawJson: unknown = await res.json();
  return parseSchema(TerrainAnalysisResponseSchema, rawJson, "terrain analysis");
}

export interface RegenerateReportParams {
  land_cover: LandCoverPrediction;
  cv_metrics: CvMetrics;
  blip_caption: string;
  vit_verification: VitVerification;
  tone: string;
  focus_area: string;
}

export async function regenerateReport(
  params: RegenerateReportParams
): Promise<GeospatialReportResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/v1/reports/regenerate`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(params),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, "Report regeneration failed"));
  }

  const rawJson: unknown = await res.json();
  return parseSchema(GeospatialReportResponseSchema, rawJson, "report");
}

const ESA_WORLDCOVER_CODES = new Set([10, 20, 30, 40, 50, 60, 80, 90, 95, 100]);

export const FloodAssessmentRequestSchema = z.object({
  elevation: z.number().min(-500).max(9000),
  slope: z.number().min(0).max(90),
  water_occurrence: z.number().min(0).max(100),
  landcover: z
    .number()
    .int()
    .refine((code) => ESA_WORLDCOVER_CODES.has(code), {
      message: "Invalid ESA WorldCover class code.",
    }),
  flow_accumulation: z.number().min(0),
});

export const FloodAssessmentResponseSchema = z.object({
  model_score: z.number().min(0).max(1),
  prediction: z.string(),
});

export type FloodAssessmentRequest = z.infer<
  typeof FloodAssessmentRequestSchema
>;
export type FloodAssessmentResponse = z.infer<
  typeof FloodAssessmentResponseSchema
>;

export async function assessFloodSusceptibility(
  data: FloodAssessmentRequest
): Promise<FloodAssessmentResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/v1/flood-assessment`, {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(data),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, "Flood assessment failed"));
  }

  const rawJson: unknown = await res.json();
  return parseSchema(FloodAssessmentResponseSchema, rawJson, "flood assessment");
}

export const StereoWindowResultSchema = z.object({
  window_size: z.string().min(1),
  min_disparity: z.number().min(0),
  max_disparity: z.number().min(0),
  mean_disparity: z.number().min(0),
  valid_pixel_pct: z.number().min(0).max(100),
  mean_depth_m: z.number().min(0),
  min_depth_m: z.number().min(0),
  max_depth_m: z.number().min(0),
  runtime_ms: z.number().min(0),
  disparity_heatmap: z.string().startsWith("data:image/png;base64,"),
  depth_heatmap: z.string().startsWith("data:image/png;base64,"),
});

export const StereoDepthResponseSchema = z.object({
  image_width: z.number().int().min(1),
  image_height: z.number().int().min(1),
  baseline_m: z.number().positive(),
  focal_length_px: z.number().positive(),
  max_disparity: z.number().int().min(1),
  results: z.array(StereoWindowResultSchema).min(1),
});

export type StereoWindowResult = z.infer<typeof StereoWindowResultSchema>;
export type StereoDepthResponse = z.infer<typeof StereoDepthResponseSchema>;

export interface StereoDepthParams {
  leftFile: File;
  rightFile: File;
  windowSize: "both" | "3x3" | "20x20";
  baselineM: number;
  focalLengthPx: number;
  maxDisparity: number;
}

export async function computeStereoDepth(
  params: StereoDepthParams
): Promise<StereoDepthResponse> {
  const formData = new FormData();
  formData.append("left_image", params.leftFile);
  formData.append("right_image", params.rightFile);
  formData.append("window_size", params.windowSize);
  formData.append("baseline_m", String(params.baselineM));
  formData.append("focal_length_px", String(params.focalLengthPx));
  formData.append("max_disparity", String(params.maxDisparity));

  const res = await fetch(`${getApiBaseUrl()}/api/v1/stereo/compute-depth`, {
    method: "POST",
    headers: buildHeaders(),
    body: formData,
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, "Stereo depth request failed"));
  }

  const rawJson: unknown = await res.json();
  return parseSchema(StereoDepthResponseSchema, rawJson, "stereo depth");
}
