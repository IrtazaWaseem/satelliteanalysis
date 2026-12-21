"""Probe which Gemini API models respond with structured JSON using your API key."""

import json
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google import genai

from app.config import settings
from app.schemas import (
    ClassProbability,
    CvMetrics,
    LandCoverPrediction,
    ReportSections,
    VitVerification,
)
from app.services.reporting import synthesize_report

# Candidate Gemini models with their minimum safe thinking_level
CANDIDATE_MODELS: list[tuple[str, str]] = [
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.6-flash", "low"),
    ("gemini-3.8-flash", "low"),
    ("gemini-3.1-flash-lite", "minimal"),
    ("gemini-helium", "minimal"),
    ("gemini-4-hydrogen", "low"),
    ("gemini-4-neon", "low"),
    ("gemini-4-carbon", "low"),
]

SAMPLE_SYSTEM_PROMPT = (
    "You are a geospatial analyst. Return ONLY valid JSON with keys: "
    "executive_summary, land_cover_notes, water_and_roads, risk_advisory."
)
SAMPLE_USER_PROMPT = (
    "Write 1 concise sentence per key based strictly on: "
    '{"cnn_land_cover": "River", "cnn_confidence_pct": 94.5, '
    '"water_coverage_pct": 42.1, "vegetation_coverage_pct": 28.4, '
    '"canny_edge_density_pct": 6.2}.'
)


def probe_single_model(
    client: Any,
    model_id: str,
    thinking_level: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        interaction = client.interactions.create(
            model=model_id,
            system_instruction=SAMPLE_SYSTEM_PROMPT,
            input=SAMPLE_USER_PROMPT,
            generation_config={
                "thinking_level": thinking_level,
                "max_output_tokens": 512,
            },
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ReportSections.model_json_schema(),
            },
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw_text = str(getattr(interaction, "output_text", "") or "").strip()
        validated = ReportSections.model_validate_json(raw_text)
        return {
            "model": model_id,
            "thinking": thinking_level,
            "ok": True,
            "latency_ms": elapsed_ms,
            "preview": validated.executive_summary[:70],
            "error": "",
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        err_msg = str(exc).replace("\n", " ")[:110]
        return {
            "model": model_id,
            "thinking": thinking_level,
            "ok": False,
            "latency_ms": elapsed_ms,
            "preview": "",
            "error": err_msg,
        }


def run_gemini_probe() -> list[dict[str, Any]]:
    assert settings.gemini_configured, (
        "GEMINI_API_KEY is missing or still set to placeholder in backend/.env"
    )

    client = genai.Client(api_key=settings.gemini_api_key)

    print("\n=== 1. Models Visible to Your API Key (client.models.list) ===")
    try:
        listed = [m.name for m in client.models.list() if isinstance(m.name, str)]
        gemini_listed = [name for name in listed if "gemini" in name.lower()]
        print(f"Found {len(gemini_listed)} Gemini entries (showing first 15):")
        for name in gemini_listed[:15]:
            print(f"  - {name}")
    except Exception as exc:
        print(f"  Could not list models: {exc}")

    print("\n=== 2. Probing Candidate Models (Interactions API + JSON Schema) ===")
    results: list[dict[str, Any]] = []
    for model_id, thinking_level in CANDIDATE_MODELS:
        res = probe_single_model(client, model_id, thinking_level)
        results.append(res)
        status = "PASS" if res["ok"] else "FAIL"
        detail = res["preview"] if res["ok"] else res["error"]
        print(
            f"[{status}] {model_id:<24} | {res['latency_ms']:>7.1f} ms | {detail}"
        )

    working = sorted(
        [r for r in results if r["ok"]],
        key=lambda item: item["latency_ms"],
    )
    print("\n=== 3. Recommendation ===")
    if working:
        best = working[0]
        print(
            f"Fastest working model: {best['model']} ({best['latency_ms']} ms)\n"
            f"Set in backend/.env:\n"
            f"  LLM_PROVIDER=gemini\n"
            f"  GEMINI_MODEL={best['model']}\n"
            f"  GEMINI_THINKING_LEVEL={best['thinking']}"
        )
    else:
        print(
            "No candidate model responded. Check your GEMINI_API_KEY, quota/billing, "
            "or network/firewall access to generativelanguage.googleapis.com."
        )
    return results


def test_at_least_one_gemini_model_responds() -> None:
    """Pytest check verifying at least one Gemini model returns valid ReportSections JSON."""
    results = run_gemini_probe()
    working = [r for r in results if r["ok"]]
    assert len(working) >= 1, "No Gemini model succeeded with the configured API key."


def test_reporting_service_uses_configured_gemini_model() -> None:
    """Verify app.services.reporting.synthesize_report uses live Gemini (not template fallback)."""
    assert settings.gemini_configured, "Set GEMINI_API_KEY in backend/.env first."

    land_cover = LandCoverPrediction(
        predicted_class="River",
        confidence=0.945,
        top_k=[
            ClassProbability(label="River", probability=0.945),
            ClassProbability(label="SeaLake", probability=0.032),
            ClassProbability(label="Forest", probability=0.015),
        ],
    )
    cv_metrics = CvMetrics(
        water_pct=42.1,
        vegetation_pct=28.4,
        edge_density=0.062,
        sobel_magnitude_mean=24.8,
        vertical_texture_gradient=19.5,
    )
    vit = VitVerification(
        model_name=settings.vit_model_id,
        top_label="lakeside",
        confidence=0.71,
        status="verified",
    )

    report = synthesize_report(
        land_cover=land_cover,
        cv_metrics=cv_metrics,
        blip_caption="an aerial satellite image of a winding river bordered by green trees",
        vit_verification=vit,
        tone="Technical Analyst",
        focus_area="Flood Risk",
    )
    print("\n=== 4. synthesize_report() Output ===")
    print(json.dumps(report.model_dump(), indent=2))

    assert report.generation_mode == "llm", (
        f"Expected live Gemini output, got fallback mode: {report.generation_mode} "
        f"(configured model: {settings.gemini_model}). Pick a PASS model from the probe table."
    )
    assert report.llm_model_used == settings.gemini_model


if __name__ == "__main__":
    probe_results = run_gemini_probe()
    if any(r["ok"] for r in probe_results):
        test_reporting_service_uses_configured_gemini_model()
