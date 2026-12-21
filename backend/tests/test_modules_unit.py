"""Unit tests verifying each Computer Vision and AI module independently."""

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from app.schemas import CvMetrics, LandCoverPrediction
from app.services.cv_metrics import extract_cv_metrics
from app.services.inference import (
    EUROSAT_CLASSES,
    ModelBundle,
    decode_image_bytes,
    predict_land_cover,
)
from app.services.reporting import build_initial_report
from app.services.risk_assessment import predict_flood_susceptibility
from app.services.stereo import compute_stereo_depth

@pytest.fixture(scope="module")
def loaded_bundle() -> ModelBundle:
    bundle = ModelBundle(settings.models_dir)
    bundle.load()
    return bundle


def _make_synthetic_tile(width: int = 128, height: int = 128) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Blue water region (left third)
    img[:, : width // 3] = (30, 90, 210)
    # Green vegetation region (middle third)
    img[:, width // 3 : (2 * width) // 3] = (35, 165, 55)
    # Gray urban region with bright road & building lines (right third)
    img[:, (2 * width) // 3 :] = (130, 130, 135)
    cv2.line(img, (0, height // 2), (width - 1, height // 2), (245, 245, 245), 3)
    cv2.rectangle(img, (width - 36, 16), (width - 10, 44), (240, 240, 240), 2)
    return img


def _make_synthetic_stereo_pair(
    width: int = 160,
    height: int = 120,
    fg_shift: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    bg = rng.integers(40, 170, (height, width, 3), dtype=np.uint8)
    left = bg.copy()
    right = np.roll(bg, -3, axis=1)
    patch = rng.integers(120, 250, (44, 44, 3), dtype=np.uint8)
    left[38:82, 60:104] = patch
    right[38:82, 60 - fg_shift : 104 - fg_shift] = patch
    return left, right


def test_config_and_model_artifacts_exist() -> None:
    assert (settings.models_dir / "eurosat_cnn.keras").exists()
    assert (settings.models_dir / "flood_susceptibility_mlp.keras").exists()
    assert (settings.models_dir / "flood_preprocessor.pkl").exists()
    assert settings.gemini_model != ""
    assert settings.gemini_thinking_level in {"minimal", "low", "medium", "high"}


def test_module1_opencv_metrics_and_six_visual_stages() -> None:
    tile = _make_synthetic_tile()
    metrics, visuals = extract_cv_metrics(tile)

    assert metrics["water_pct"] > 15.0
    assert metrics["vegetation_pct"] > 15.0
    assert 0.0 < metrics["edge_density"] <= 1.0
    assert metrics["sobel_magnitude_mean"] > 0.0
    assert 0.0 <= metrics["vertical_texture_gradient"] <= 100.0

    expected_stages = {
        "water_mask",
        "vegetation_mask",
        "sharpened",
        "sobel_magnitude",
        "canny_edges",
        "perspective_warped",
    }
    assert set(visuals.keys()) == expected_stages
    for stage_name, data_uri in visuals.items():
        assert data_uri.startswith("data:image/png;base64,"), f"Bad URI in {stage_name}"
        assert len(data_uri) > 100


def test_module1_rejects_non_rgb_input() -> None:
    gray = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="RGB"):
        extract_cv_metrics(gray)


def test_module1_eurosat_cnn_inference(loaded_bundle: ModelBundle) -> None:
    tile = _make_synthetic_tile()
    buf = io.BytesIO()
    Image.fromarray(tile).save(buf, format="PNG")
    decoded = decode_image_bytes(buf.getvalue())

    pred = predict_land_cover(loaded_bundle, decoded, top_k=3)
    assert isinstance(pred, LandCoverPrediction)
    assert pred.predicted_class in EUROSAT_CLASSES
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.top_k) == 3
    assert pred.top_k[0].label == pred.predicted_class


def test_module2_flood_susceptibility_mlp(loaded_bundle: ModelBundle) -> None:
    res = predict_flood_susceptibility(
        bundle=loaded_bundle,
        elevation=85.77,
        slope=0.0039,
        water_occurrence=50.0,
        landcover=80,
        flow_accumulation=29.0,
    )
    assert 0.0 <= res.model_score <= 1.0
    assert res.prediction in {"Susceptible", "Not classified as susceptible"}


def test_module3_stereo_ssd_disparity_both_windows() -> None:
    left, right = _make_synthetic_stereo_pair()
    out = compute_stereo_depth(
        left_rgb=left,
        right_rgb=right,
        window_mode="both",
        baseline_m=0.5,
        focal_length_px=700.0,
        max_disparity=64,
    )
    assert out["image_width"] == 160
    assert out["image_height"] == 120
    results = out["results"]
    assert isinstance(results, list) and len(results) == 2
    assert [r["window_size"] for r in results] == ["3x3", "20x20"]

    for item in results:
        assert item["valid_pixel_pct"] > 50.0
        assert item["mean_depth_m"] > 0.0
        assert item["disparity_heatmap"].startswith("data:image/png;base64,")
        assert item["depth_heatmap"].startswith("data:image/png;base64,")


def test_module3_stereo_rejects_mismatched_dimensions() -> None:
    left = np.zeros((100, 120, 3), dtype=np.uint8)
    right = np.zeros((100, 140, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="do not match"):
        compute_stereo_depth(left, right)


def test_module4_initial_report_pipeline(loaded_bundle: ModelBundle) -> None:
    tile = _make_synthetic_tile()
    metrics_dict, _ = extract_cv_metrics(tile)
    land_cover = predict_land_cover(loaded_bundle, tile)
    report = build_initial_report(tile, land_cover, CvMetrics(**metrics_dict))

    assert report.blip_caption
    assert report.sections.executive_summary
    assert report.sections.land_cover_notes
    assert report.sections.water_and_roads
    assert report.sections.risk_advisory
