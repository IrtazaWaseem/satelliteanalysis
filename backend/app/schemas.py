from pydantic import BaseModel, Field
from typing import Literal

class ClassProbability(BaseModel):
    label: str = Field(..., min_length=1)
    probability: float = Field(..., ge=0.0, le=1.0)


class LandCoverPrediction(BaseModel):
    predicted_class: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_k: list[ClassProbability]


class CvMetrics(BaseModel):
    water_pct: float = Field(..., ge=0.0, le=100.0)
    vegetation_pct: float = Field(..., ge=0.0, le=100.0)
    edge_density: float = Field(..., ge=0.0, le=1.0)
    sobel_magnitude_mean: float = Field(..., ge=0.0)
    vertical_texture_gradient: float = Field(..., ge=0.0, le=100.0)


class CvVisualStages(BaseModel):
    water_mask: str = Field(..., min_length=1)
    vegetation_mask: str = Field(..., min_length=1)
    sharpened: str = Field(..., min_length=1)
    sobel_magnitude: str = Field(..., min_length=1)
    canny_edges: str = Field(..., min_length=1)
    perspective_warped: str = Field(..., min_length=1)


class VitVerification(BaseModel):
    model_name: str = Field(..., min_length=1)
    top_label: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    status: str = Field(..., min_length=1)


class ReportSections(BaseModel):
    executive_summary: str = Field(..., min_length=1)
    land_cover_notes: str = Field(..., min_length=1)
    water_and_roads: str = Field(..., min_length=1)
    risk_advisory: str = Field(..., min_length=1)


class GeospatialReportResponse(BaseModel):
    blip_caption: str = Field(..., min_length=1)
    vit_verification: VitVerification
    llm_model_used: str = Field(..., min_length=1)
    generation_mode: str = Field(..., min_length=1)
    tone: str = Field(..., min_length=1)
    focus_area: str = Field(..., min_length=1)
    sections: ReportSections


class ReportRegenerateRequest(BaseModel):
    land_cover: LandCoverPrediction
    cv_metrics: CvMetrics
    blip_caption: str = Field(..., min_length=1)
    vit_verification: VitVerification
    tone: str = Field(default="Technical Analyst", min_length=1)
    focus_area: str = Field(default="General Overview", min_length=1)


class TerrainAnalysisResponse(BaseModel):
    land_cover: LandCoverPrediction
    cv_metrics: CvMetrics
    cv_visuals: CvVisualStages
    intelligence_report: GeospatialReportResponse


EsaWorldCoverCode = Literal[10, 20, 30, 40, 50, 60, 80, 90, 95, 100]


class FloodAssessmentRequest(BaseModel):
    elevation: float
    slope: float = Field(..., ge=0)
    water_occurrence: float = Field(..., ge=0, le=100)
    landcover: EsaWorldCoverCode
    flow_accumulation: float = Field(..., ge=0)


class FloodAssessmentResponse(BaseModel):
    model_score: float = Field(..., ge=0, le=1)
    prediction: str


class StereoWindowResult(BaseModel):
    window_size: str = Field(..., min_length=1)
    min_disparity: float = Field(..., ge=0.0)
    max_disparity: float = Field(..., ge=0.0)
    mean_disparity: float = Field(..., ge=0.0)
    valid_pixel_pct: float = Field(..., ge=0.0, le=100.0)
    mean_depth_m: float = Field(..., ge=0.0)
    min_depth_m: float = Field(..., ge=0.0)
    max_depth_m: float = Field(..., ge=0.0)
    runtime_ms: float = Field(..., ge=0.0)
    disparity_heatmap: str = Field(..., min_length=1)
    depth_heatmap: str = Field(..., min_length=1)


class StereoDepthResponse(BaseModel):
    image_width: int = Field(..., ge=1)
    image_height: int = Field(..., ge=1)
    baseline_m: float = Field(..., gt=0.0)
    focal_length_px: float = Field(..., gt=0.0)
    max_disparity: int = Field(..., ge=1)
    results: list[StereoWindowResult]
