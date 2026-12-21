import io
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.schemas import (
    FloodAssessmentResponse,
    GeospatialReportResponse,
    StereoDepthResponse,
    TerrainAnalysisResponse,
)


@pytest.fixture(scope="module")
def api_client() -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client

def _png_bytes(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _sample_tile_bytes() -> bytes:
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:, :42] = (25, 95, 215)
    img[:, 42:84] = (30, 160, 50)
    img[:, 84:] = (140, 140, 145)
    cv2.line(img, (0, 64), (127, 64), (250, 250, 250), 3)
    return _png_bytes(img)


def _sample_stereo_bytes() -> tuple[bytes, bytes]:
    rng = np.random.default_rng(11)
    bg = rng.integers(35, 175, (120, 160, 3), dtype=np.uint8)
    left = bg.copy()
    right = np.roll(bg, -4, axis=1)
    patch = rng.integers(120, 250, (40, 40, 3), dtype=np.uint8)
    left[40:80, 60:100] = patch
    right[40:80, 50:90] = patch
    return _png_bytes(left), _png_bytes(right)


def test_health_endpoint(api_client: TestClient) -> None:
    res = api_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "gemini_model" in body
    assert "gemini_configured" in body


def test_cors_preflight_allows_react_frontend_and_ngrok_header(
    api_client: TestClient,
) -> None:
    res = api_client.options(
        "/api/v1/analyze",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,ngrok-skip-browser-warning",
        },
    )
    assert res.status_code == 200
    assert "access-control-allow-origin" in res.headers


def test_analyze_and_regenerate_report_pipeline(api_client: TestClient) -> None:
    # Step 1: POST /api/v1/analyze
    res = api_client.post(
        "/api/v1/analyze",
        files={"file": ("tile.png", _sample_tile_bytes(), "image/png")},
    )
    assert res.status_code == 200, res.text
    parsed = TerrainAnalysisResponse.model_validate(res.json())
    assert len(parsed.land_cover.top_k) == 3
    assert parsed.cv_visuals.perspective_warped.startswith("data:image/png;base64,")
    assert parsed.intelligence_report.sections.executive_summary

    # Step 2: POST /api/v1/reports/regenerate using outputs from Step 1
    regen_payload = {
        "land_cover": parsed.land_cover.model_dump(),
        "cv_metrics": parsed.cv_metrics.model_dump(),
        "blip_caption": parsed.intelligence_report.blip_caption,
        "vit_verification": parsed.intelligence_report.vit_verification.model_dump(),
        "tone": "Executive Brief",
        "focus_area": "Flood Risk",
    }
    regen_res = api_client.post("/api/v1/reports/regenerate", json=regen_payload)
    assert regen_res.status_code == 200, regen_res.text
    regen_parsed = GeospatialReportResponse.model_validate(regen_res.json())
    assert regen_parsed.tone == "Executive Brief"
    assert regen_parsed.focus_area == "Flood Risk"
    assert regen_parsed.sections.risk_advisory


def test_flood_assessment_endpoint(api_client: TestClient) -> None:
    payload = {
        "elevation": 85.77,
        "slope": 0.0039,
        "water_occurrence": 50.0,
        "landcover": 80,
        "flow_accumulation": 29.0,
    }
    res = api_client.post("/api/v1/flood-assessment", json=payload)
    assert res.status_code == 200, res.text
    parsed = FloodAssessmentResponse.model_validate(res.json())
    assert 0.0 <= parsed.model_score <= 1.0


def test_stereo_compute_depth_endpoint(api_client: TestClient) -> None:
    left_bytes, right_bytes = _sample_stereo_bytes()
    res = api_client.post(
        "/api/v1/stereo/compute-depth",
        files={
            "left_image": ("left.png", left_bytes, "image/png"),
            "right_image": ("right.png", right_bytes, "image/png"),
        },
        data={
            "window_size": "both",
            "baseline_m": "0.5",
            "focal_length_px": "700",
            "max_disparity": "64",
        },
    )
    assert res.status_code == 200, res.text
    parsed = StereoDepthResponse.model_validate(res.json())
    assert len(parsed.results) == 2
    assert [r.window_size for r in parsed.results] == ["3x3", "20x20"]


def test_error_handling_invalid_inputs(api_client: TestClient) -> None:
    # Wrong MIME type -> 400
    bad_mime = api_client.post(
        "/api/v1/analyze",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_mime.status_code == 400

    # Empty image -> 400
    empty_file = api_client.post(
        "/api/v1/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    # Negative slope -> 422
    bad_flood = api_client.post(
        "/api/v1/flood-assessment",
        json={
            "elevation": 50,
            "slope": -5,
            "water_occurrence": 10,
            "landcover": 50,
            "flow_accumulation": 10,
        },
    )
    assert bad_flood.status_code == 422

    # Mismatched stereo dimensions -> 422
    small = _png_bytes(np.zeros((64, 64, 3), dtype=np.uint8))
    large = _png_bytes(np.zeros((80, 90, 3), dtype=np.uint8))
    bad_stereo = api_client.post(
        "/api/v1/stereo/compute-depth",
        files={
            "left_image": ("l.png", small, "image/png"),
            "right_image": ("r.png", large, "image/png"),
        },
    )
    assert bad_stereo.status_code == 422
    # Unknown ESA WorldCover code -> 422
    bad_landcover = api_client.post(
        "/api/v1/flood-assessment",
        json={
            "elevation": 50,
            "slope": 1.2,
            "water_occurrence": 10,
            "landcover": 999,
            "flow_accumulation": 10,
        },
    )
    assert bad_landcover.status_code == 422
