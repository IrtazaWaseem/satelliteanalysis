import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.schemas import (
    CvMetrics,
    CvVisualStages,
    FloodAssessmentRequest,
    FloodAssessmentResponse,
    GeospatialReportResponse,
    ReportRegenerateRequest,
    StereoDepthResponse,
    TerrainAnalysisResponse,
)
from app.services.cv_metrics import extract_cv_metrics
from app.services.inference import (
    ModelBundle,
    decode_image_bytes,
    predict_land_cover,
)
from app.services.reporting import build_initial_report, synthesize_report
from app.services.risk_assessment import predict_flood_susceptibility
from app.services.stereo import compute_stereo_depth

logger = logging.getLogger(__name__)


def _run_analysis_pipeline(
    bundle: ModelBundle,
    image_bytes: bytes,
) -> TerrainAnalysisResponse:
    image_rgb = decode_image_bytes(image_bytes)
    metrics, visuals = extract_cv_metrics(image_rgb)
    land_cover = predict_land_cover(bundle, image_rgb)

    cv_metrics = CvMetrics(**metrics)
    cv_visuals = CvVisualStages(**visuals)
    intelligence_report = build_initial_report(
        image_rgb=image_rgb,
        land_cover=land_cover,
        cv_metrics=cv_metrics,
    )
    return TerrainAnalysisResponse(
        land_cover=land_cover,
        cv_metrics=cv_metrics,
        cv_visuals=cv_visuals,
        intelligence_report=intelligence_report,
    )


def _run_stereo_pipeline(
    left_bytes: bytes,
    right_bytes: bytes,
    window_size: str,
    baseline_m: float,
    focal_length_px: float,
    max_disparity: int,
) -> StereoDepthResponse:
    left_rgb = decode_image_bytes(left_bytes)
    right_rgb = decode_image_bytes(right_bytes)
    payload = compute_stereo_depth(
        left_rgb=left_rgb,
        right_rgb=right_rgb,
        window_mode=window_size,
        baseline_m=baseline_m,
        focal_length_px=focal_length_px,
        max_disparity=max_disparity,
    )
    return StereoDepthResponse.model_validate(payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = ModelBundle(settings.models_dir)
    bundle.load()
    app.state.models = bundle
    yield


app = FastAPI(
    title="Terrain Analysis API",
    version="1.3.1",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=settings.allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "gemini_model": settings.gemini_model,
        "gemini_configured": settings.gemini_configured,
        "hf_vision": settings.enable_hf_vision,
        "vit_verify": settings.enable_vit,
    }


@app.post(
    "/api/v1/analyze",
    response_model=TerrainAnalysisResponse,
)
async def analyze_terrain(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> TerrainAnalysisResponse:
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG, or WebP image.",
        )

    image_bytes = await file.read(settings.max_upload_size_bytes + 1)
    await file.close()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(image_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB.",
        )

    try:
        bundle: ModelBundle = request.app.state.models
        return await run_in_threadpool(
            _run_analysis_pipeline,
            bundle,
            image_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Image analysis failed.")
        raise HTTPException(
            status_code=500,
            detail="Image analysis failed.",
        ) from exc


@app.post(
    "/api/v1/reports/regenerate",
    response_model=GeospatialReportResponse,
)
def regenerate_report(
    payload: ReportRegenerateRequest,
) -> GeospatialReportResponse:
    try:
        return synthesize_report(
            land_cover=payload.land_cover,
            cv_metrics=payload.cv_metrics,
            blip_caption=payload.blip_caption,
            vit_verification=payload.vit_verification,
            tone=payload.tone,
            focus_area=payload.focus_area,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Report regeneration failed.")
        raise HTTPException(
            status_code=500,
            detail="Report regeneration failed.",
        ) from exc


@app.post(
    "/api/v1/flood-assessment",
    response_model=FloodAssessmentResponse,
)
def flood_assessment(
    request: Request,
    data: FloodAssessmentRequest,
) -> FloodAssessmentResponse:
    try:
        bundle: ModelBundle = request.app.state.models
        return predict_flood_susceptibility(
            bundle=bundle,
            elevation=data.elevation,
            slope=data.slope,
            water_occurrence=data.water_occurrence,
            landcover=data.landcover,
            flow_accumulation=data.flow_accumulation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Flood assessment failed.")
        raise HTTPException(
            status_code=500,
            detail="Flood assessment failed.",
        ) from exc


@app.post(
    "/api/v1/stereo/compute-depth",
    response_model=StereoDepthResponse,
)
async def stereo_compute_depth(
    left_image: Annotated[UploadFile, File(...)],
    right_image: Annotated[UploadFile, File(...)],
    window_size: Annotated[str, Form()] = "both",
    baseline_m: Annotated[float, Form(gt=0.0, allow_inf_nan=False)] = 0.5,
    focal_length_px: Annotated[float, Form(gt=0.0, allow_inf_nan=False)] = 700.0,
    max_disparity: Annotated[int, Form(ge=8, le=128)] = 64,
) -> StereoDepthResponse:
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    for upload, side in ((left_image, "Left"), (right_image, "Right")):
        if upload.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"{side} stereo image must be JPEG, PNG, or WebP.",
            )

    left_bytes = await left_image.read(settings.max_upload_size_bytes + 1)
    right_bytes = await right_image.read(settings.max_upload_size_bytes + 1)
    await left_image.close()
    await right_image.close()

    if not left_bytes or not right_bytes:
        raise HTTPException(
            status_code=400,
            detail="Both left and right stereo images are required.",
        )

    if (
        len(left_bytes) > settings.max_upload_size_bytes
        or len(right_bytes) > settings.max_upload_size_bytes
    ):
        raise HTTPException(
            status_code=413,
            detail="Each stereo image must not exceed 10 MB.",
        )

    try:
        return await run_in_threadpool(
            _run_stereo_pipeline,
            left_bytes,
            right_bytes,
            window_size,
            baseline_m,
            focal_length_px,
            max_disparity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Stereo depth computation failed.")
        raise HTTPException(
            status_code=500,
            detail="Stereo depth computation failed.",
        ) from exc
