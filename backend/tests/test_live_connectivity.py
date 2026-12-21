"""Live connectivity smoke test against localhost or a Google Colab pyngrok URL.

Usage:
    python tests/test_live_connectivity.py
    python tests/test_live_connectivity.py https://xxxx.ngrok-free.app
"""

import io
import sys
import time

import cv2
import httpx
import numpy as np
from PIL import Image


def _make_png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    base_url = (
        sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    ).rstrip("/")
    headers = {"ngrok-skip-browser-warning": "1"}

    print(f"Testing live backend connectivity at: {base_url}\n")

    with httpx.Client(timeout=45.0, headers=headers) as client:
        # 1. Health Check
        t0 = time.perf_counter()
        r = client.get(f"{base_url}/health")
        r.raise_for_status()
        print(f"[PASS] GET /health ({(time.perf_counter() - t0) * 1000:.0f} ms) -> {r.json()}")

        # 2. Module 01: Analyze Tile + LLM Report
        tile = np.zeros((128, 128, 3), dtype=np.uint8)
        tile[:, :45] = (30, 90, 210)
        tile[:, 45:90] = (35, 165, 55)
        tile[:, 90:] = (135, 135, 140)
        cv2.line(tile, (0, 64), (127, 64), (250, 250, 250), 3)

        t0 = time.perf_counter()
        r = client.post(
            f"{base_url}/api/v1/analyze",
            files={"file": ("live_tile.png", _make_png(tile), "image/png")},
        )
        r.raise_for_status()
        analyze_data = r.json()
        rep = analyze_data["intelligence_report"]
        print(
            f"[PASS] POST /api/v1/analyze ({(time.perf_counter() - t0) * 1000:.0f} ms) -> "
            f"CNN={analyze_data['land_cover']['predicted_class']}, "
            f"LLM={rep['llm_model_used']} ({rep['generation_mode']})"
        )

        # 3. Module 01b: Regenerate Report
        t0 = time.perf_counter()
        r = client.post(
            f"{base_url}/api/v1/reports/regenerate",
            json={
                "land_cover": analyze_data["land_cover"],
                "cv_metrics": analyze_data["cv_metrics"],
                "blip_caption": rep["blip_caption"],
                "vit_verification": rep["vit_verification"],
                "tone": "Simple Summary",
                "focus_area": "Urban Infrastructure",
            },
        )
        r.raise_for_status()
        regen = r.json()
        print(
            f"[PASS] POST /api/v1/reports/regenerate ({(time.perf_counter() - t0) * 1000:.0f} ms) -> "
            f"mode={regen['generation_mode']}, model={regen['llm_model_used']}"
        )

        # 4. Module 02: Flood Risk Assessment
        t0 = time.perf_counter()
        r = client.post(
            f"{base_url}/api/v1/flood-assessment",
            json={
                "elevation": 85.77,
                "slope": 0.0039,
                "water_occurrence": 50.0,
                "landcover": 80,
                "flow_accumulation": 29.0,
            },
        )
        r.raise_for_status()
        print(
            f"[PASS] POST /api/v1/flood-assessment ({(time.perf_counter() - t0) * 1000:.0f} ms) -> "
            f"{r.json()}"
        )

        # 5. Module 03: Stereo Depth
        rng = np.random.default_rng(3)
        bg = rng.integers(40, 170, (120, 160, 3), dtype=np.uint8)
        left = bg.copy()
        right = np.roll(bg, -5, axis=1)
        t0 = time.perf_counter()
        r = client.post(
            f"{base_url}/api/v1/stereo/compute-depth",
            files={
                "left_image": ("left.png", _make_png(left), "image/png"),
                "right_image": ("right.png", _make_png(right), "image/png"),
            },
            data={"window_size": "both", "baseline_m": "0.5", "focal_length_px": "700"},
        )
        r.raise_for_status()
        stereo_data = r.json()
        windows = ", ".join(
            f"{w['window_size']} ({w['runtime_ms']} ms)"
            for w in stereo_data["results"]
        )
        print(
            f"[PASS] POST /api/v1/stereo/compute-depth ({(time.perf_counter() - t0) * 1000:.0f} ms) -> "
            f"{windows}"
        )

    print("\nAll live connectivity checks passed!")


if __name__ == "__main__":
    main()
