import json
import logging
import re
import threading
import time
from typing import Any, cast

import numpy as np
from PIL import Image

from app.config import settings
from app.schemas import (
    CvMetrics,
    GeospatialReportResponse,
    LandCoverPrediction,
    ReportSections,
    VitVerification,
)

logger = logging.getLogger(__name__)

# Retry Hugging Face model downloads/loading after a transient failure cooldown.
_HF_RETRY_COOLDOWN_SECONDS = 60.0

# Maps EuroSAT land-cover classes to ImageNet-1k scene keywords for ViT cross-checking.
EUROSAT_VIT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "AnnualCrop": ("field", "plain", "prairie", "hay", "corn", "farm", "valley"),
    "Forest": ("forest", "wood", "tree", "jungle", "park", "canopy", "lumber"),
    "HerbaceousVegetation": ("meadow", "grass", "lawn", "heath", "plain", "pasture"),
    "Highway": ("highway", "road", "bridge", "viaduct", "street", "freeway", "expressway"),
    "Industrial": ("factory", "warehouse", "container", "mill", "refinery", "building"),
    "Pasture": ("meadow", "pasture", "grass", "field", "prairie", "plain"),
    "PermanentCrop": ("vineyard", "orchard", "grove", "field", "garden", "farm"),
    "Residential": ("house", "roof", "street", "suburb", "neighborhood", "village", "building"),
    "River": ("river", "lake", "coast", "shore", "lakeside", "water", "valley", "stream"),
    "SeaLake": ("sea", "lake", "ocean", "coast", "lakeside", "bay", "water", "promontory"),
}

_vision_lock = threading.Lock()
_llm_lock = threading.Lock()
_infer_lock = threading.Lock()

_gemini_client: Any = None

_blip_processor: Any = None
_blip_model: Any = None
_blip_failed_at: float | None = None

_vit_processor: Any = None
_vit_model: Any = None
_vit_failed_at: float | None = None

_qwen_tokenizer: Any = None
_qwen_model: Any = None
_qwen_failed_at: float | None = None


def _in_cooldown(failed_at: float | None) -> bool:
    if failed_at is None:
        return False
    return (time.monotonic() - failed_at) < _HF_RETRY_COOLDOWN_SECONDS


def _get_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _move_inputs_to_device(
    inputs: Any,
    device: str,
    dtype: Any,
) -> dict[str, Any]:
    """Move HF BatchFeature tensors to device; cast only floating-point tensors to dtype."""
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if hasattr(value, "is_floating_point") and value.is_floating_point():
            moved[key] = value.to(device=device, dtype=dtype)
        elif hasattr(value, "to"):
            moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def _get_gemini_client() -> Any | None:
    global _gemini_client
    if not settings.gemini_configured:
        return None
    if _gemini_client is not None:
        return _gemini_client

    with _llm_lock:
        if _gemini_client is not None:
            return _gemini_client
        try:
            from google import genai

            _gemini_client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options={"timeout": 15_000, "retry_options": {"attempts": 1}},
            )
            return _gemini_client
        except Exception:
            logger.exception("Failed to initialize google-genai client.")
            return None


def _ensure_blip_loaded() -> bool:
    global _blip_processor, _blip_model, _blip_failed_at
    if _blip_model is not None and _blip_processor is not None:
        return True
    if _in_cooldown(_blip_failed_at):
        return False

    with _vision_lock:
        if _blip_model is not None and _blip_processor is not None:
            return True
        if _in_cooldown(_blip_failed_at):
            return False
        try:
            import torch
            from transformers import BlipForConditionalGeneration, BlipProcessor

            device = _get_device()
            dtype = torch.float16 if device == "cuda" else torch.float32
            processor = BlipProcessor.from_pretrained(settings.blip_model_id)
            model = cast(
                Any,
                BlipForConditionalGeneration.from_pretrained(
                    settings.blip_model_id,
                    torch_dtype=dtype,
                ),
            )
            model.to(device)
            model.eval()
            _blip_processor = processor
            _blip_model = model
            _blip_failed_at = None
            return True
        except Exception:
            logger.exception("Failed to load BLIP model '%s'.", settings.blip_model_id)
            _blip_failed_at = time.monotonic()
            return False


def _ensure_vit_loaded() -> bool:
    global _vit_processor, _vit_model, _vit_failed_at
    if _vit_model is not None and _vit_processor is not None:
        return True
    if _in_cooldown(_vit_failed_at):
        return False

    with _vision_lock:
        if _vit_model is not None and _vit_processor is not None:
            return True
        if _in_cooldown(_vit_failed_at):
            return False
        try:
            import torch
            from transformers import ViTForImageClassification, ViTImageProcessor

            device = _get_device()
            dtype = torch.float16 if device == "cuda" else torch.float32
            processor = ViTImageProcessor.from_pretrained(settings.vit_model_id)
            model = cast(
                Any,
                ViTForImageClassification.from_pretrained(
                    settings.vit_model_id,
                    torch_dtype=dtype,
                ),
            )
            model.to(device)
            model.eval()
            _vit_processor = processor
            _vit_model = model
            _vit_failed_at = None
            return True
        except Exception:
            logger.exception("Failed to load ViT model '%s'.", settings.vit_model_id)
            _vit_failed_at = time.monotonic()
            return False


def _ensure_qwen_loaded() -> bool:
    global _qwen_tokenizer, _qwen_model, _qwen_failed_at
    if _qwen_model is not None and _qwen_tokenizer is not None:
        return True
    if _in_cooldown(_qwen_failed_at):
        return False

    with _llm_lock:
        if _qwen_model is not None and _qwen_tokenizer is not None:
            return True
        if _in_cooldown(_qwen_failed_at):
            return False
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device = _get_device()
            dtype = torch.float16 if device == "cuda" else torch.float32
            tokenizer = AutoTokenizer.from_pretrained(settings.hf_llm_model_id)
            model = cast(
                Any,
                AutoModelForCausalLM.from_pretrained(
                    settings.hf_llm_model_id,
                    torch_dtype=dtype,
                ),
            )
            model.to(device)
            model.eval()
            _qwen_tokenizer = tokenizer
            _qwen_model = model
            _qwen_failed_at = None
            return True
        except Exception:
            logger.exception("Failed to load HF LLM '%s'.", settings.hf_llm_model_id)
            _qwen_failed_at = time.monotonic()
            return False


def generate_blip_caption(
    image_rgb: np.ndarray,
    fallback_label: str,
) -> str:
    """Generate a scene caption with BLIP when ENABLE_HF_VISION=true."""
    if not settings.enable_hf_vision:
        return f"Aerial satellite tile classified as {fallback_label}."

    if not _ensure_blip_loaded():
        return f"Overhead satellite view showing features consistent with {fallback_label}."

    try:
        import torch

        device = _get_device()
        dtype = torch.float16 if device == "cuda" else torch.float32
        pil_img = Image.fromarray(image_rgb).convert("RGB")
        raw_inputs = _blip_processor(
            images=pil_img,
            text="an aerial satellite image of",
            return_tensors="pt",
        )
        inputs = _move_inputs_to_device(raw_inputs, device=device, dtype=dtype)

        with _infer_lock, torch.no_grad():
            output_ids = _blip_model.generate(**inputs, max_new_tokens=40)

        caption = str(
            _blip_processor.decode(output_ids[0], skip_special_tokens=True)
        ).strip()
        return caption or f"Overhead satellite view consistent with {fallback_label}."
    except Exception:
        logger.exception("BLIP caption generation failed; using fallback caption.")
        return f"Overhead satellite view showing features consistent with {fallback_label}."


def verify_with_vit(
    image_rgb: np.ndarray,
    cnn_label: str,
) -> VitVerification:
    """Optionally cross-check CNN land-cover class against ViT ImageNet-1k context."""
    if not settings.enable_vit:
        return VitVerification(
            model_name=settings.vit_model_id,
            top_label="Not run",
            confidence=0.0,
            status="skipped",
        )

    if not _ensure_vit_loaded():
        return VitVerification(
            model_name=settings.vit_model_id,
            top_label="Unavailable",
            confidence=0.0,
            status="skipped",
        )

    try:
        import torch

        device = _get_device()
        dtype = torch.float16 if device == "cuda" else torch.float32
        pil_img = Image.fromarray(image_rgb).convert("RGB")
        raw_inputs = _vit_processor(images=pil_img, return_tensors="pt")
        inputs = _move_inputs_to_device(raw_inputs, device=device, dtype=dtype)

        with _infer_lock, torch.no_grad():
            logits = _vit_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            top_prob, top_idx = torch.max(probs, dim=-1)

        label_map = cast(dict[int, str], _vit_model.config.id2label)
        top_label = str(label_map.get(int(top_idx.item()), "unknown"))
        confidence = round(float(top_prob.item()), 4)

        keywords = EUROSAT_VIT_KEYWORDS.get(cnn_label, ())
        status = (
            "verified"
            if any(word in top_label.lower() for word in keywords)
            else "inconclusive"
        )

        return VitVerification(
            model_name=settings.vit_model_id,
            top_label=top_label,
            confidence=confidence,
            status=status,
        )
    except Exception:
        logger.exception("ViT verification failed; skipping scene check.")
        return VitVerification(
            model_name=settings.vit_model_id,
            top_label="Inference error",
            confidence=0.0,
            status="skipped",
        )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _extract_numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def _passes_number_grounding(user_msg: str, sections: ReportSections) -> bool:
    """Reject LLM outputs that hallucinate large measurements not present in inputs."""
    allowed = _extract_numbers(user_msg) + [100.0]
    combined = " ".join(sections.model_dump().values())
    for num in _extract_numbers(combined):
        if num > 10.0 and all(abs(num - ref) > 1.0 for ref in allowed):
            return False
    return True


def _build_grounded_prompts(
    land_cover: LandCoverPrediction,
    cv_metrics: CvMetrics,
    blip_caption: str,
    vit_verification: VitVerification,
    tone: str,
    focus_area: str,
) -> tuple[str, str]:
    payload: dict[str, Any] = {
        "cnn_land_cover": land_cover.predicted_class,
        "cnn_confidence_pct": round(land_cover.confidence * 100.0, 2),
        "top_k_classes": [
            {"label": item.label, "pct": round(item.probability * 100.0, 2)}
            for item in land_cover.top_k
        ],
        "blue_water_proxy_pct": cv_metrics.water_pct,
        "green_vegetation_proxy_pct": cv_metrics.vegetation_pct,
        "canny_edge_density_pct": round(cv_metrics.edge_density * 100.0, 2),
        "sobel_magnitude_mean": cv_metrics.sobel_magnitude_mean,
        "vertical_texture_gradient": cv_metrics.vertical_texture_gradient,
        "blip_caption": blip_caption,
        "vit_status": vit_verification.status,
    }
    if vit_verification.status != "skipped":
        payload["vit_scene_context"] = vit_verification.top_label

    system_msg = (
        "You are a geospatial computer-vision analyst. Return ONLY a valid JSON "
        "object with exactly these four string keys: executive_summary, "
        "land_cover_notes, water_and_roads, risk_advisory. "
        "Use ONLY the numbers present in the input JSON. Never invent elevation, "
        "coordinates, rainfall, or extra percentages."
    )
    user_msg = (
        f"Tone: {tone}\n"
        f"Focus Area: {focus_area}\n"
        "Write a concise 2-to-3 sentence value for each key grounded strictly in:\n"
        f"{json.dumps(payload, indent=2)}"
    )
    return system_msg, user_msg


def _try_gemini(
    system_msg: str,
    user_msg: str,
) -> tuple[ReportSections, str] | None:
    client = _get_gemini_client()
    if client is None:
        return None

    try:
        interaction = client.interactions.create(
            model=settings.gemini_model,
            system_instruction=system_msg,
            input=user_msg,
            generation_config={
                "thinking_level": settings.gemini_thinking_level,
                "max_output_tokens": settings.gemini_max_output_tokens,
            },
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ReportSections.model_json_schema(),
            },
        )
        raw_output = str(getattr(interaction, "output_text", "") or "")
        if not raw_output.strip():
            logger.warning(
                "Gemini model '%s' returned empty output_text.",
                settings.gemini_model,
            )
            return None

        try:
            sections = ReportSections.model_validate_json(raw_output)
        except Exception:
            parsed = _extract_json_object(raw_output)
            if not parsed:
                logger.warning(
                    "Gemini model '%s' returned non-JSON payload; falling back.",
                    settings.gemini_model,
                )
                return None
            sections = ReportSections.model_validate(parsed)

        if not _passes_number_grounding(user_msg, sections):
            logger.warning(
                "Gemini model '%s' introduced ungrounded numeric claims; falling back.",
                settings.gemini_model,
            )
            return None

        return sections, settings.gemini_model
    except Exception:
        logger.exception(
            "Gemini report synthesis failed for model '%s'; falling back.",
            settings.gemini_model,
        )
        return None


def _try_qwen_transformers(
    system_msg: str,
    user_msg: str,
) -> tuple[ReportSections, str] | None:
    if not _ensure_qwen_loaded():
        return None

    try:
        import torch

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        text = _qwen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = _qwen_tokenizer([text], return_tensors="pt").to(
            _qwen_model.device
        )

        with _infer_lock, torch.no_grad():
            generated_ids = _qwen_model.generate(
                **model_inputs,
                max_new_tokens=360,
                do_sample=False,
            )

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(
                model_inputs.input_ids, generated_ids, strict=False
            )
        ]
        raw_output = str(
            _qwen_tokenizer.batch_decode(trimmed, skip_special_tokens=True)[0]
        )
        parsed = _extract_json_object(raw_output)
        if not parsed:
            logger.warning(
                "HF LLM '%s' returned non-JSON output.", settings.hf_llm_model_id
            )
            return None

        sections = ReportSections.model_validate(parsed)
        if not _passes_number_grounding(user_msg, sections):
            logger.warning(
                "HF LLM '%s' introduced ungrounded numbers; falling back.",
                settings.hf_llm_model_id,
            )
            return None

        return sections, settings.hf_llm_model_id
    except Exception:
        logger.exception(
            "HF LLM '%s' generation failed; falling back.", settings.hf_llm_model_id
        )
        return None


def _build_template_sections(
    land_cover: LandCoverPrediction,
    cv_metrics: CvMetrics,
    blip_caption: str,
    vit_verification: VitVerification,
    tone: str,
    focus_area: str,
) -> ReportSections:
    conf_pct = round(land_cover.confidence * 100.0, 1)
    edge_pct = round(cv_metrics.edge_density * 100.0, 2)
    top_alts = ", ".join(
        f"{item.label} ({item.probability * 100.0:.1f}%)"
        for item in land_cover.top_k[1:3]
    )

    if cv_metrics.water_pct >= 25.0 or land_cover.predicted_class in {
        "River",
        "SeaLake",
    }:
        risk_line = (
            "Elevated surface-water proxy presence is visible in this RGB tile. "
            "Pair these visual metrics with DEM elevation, slope, and flow accumulation "
            "in Module 02 (Flood Risk Assessment) before drawing flood conclusions."
        )
    elif edge_pct >= 12.0 or land_cover.predicted_class in {
        "Residential",
        "Industrial",
        "Highway",
    }:
        risk_line = (
            "High structural edge density indicates built-up surface features that can "
            "increase runoff sensitivity. Verify terrain elevation and drainage metrics "
            "in Module 02 and stereo depth profiles in Module 03."
        )
    else:
        risk_line = (
            "Visual features suggest mostly open or vegetated terrain with lower built-up "
            "edge density. Confirm true hydrological susceptibility using Module 02 terrain inputs."
        )

    vit_note = (
        f"ViT scene verification ({vit_verification.top_label}) marked the prediction as "
        f"{vit_verification.status}."
        if vit_verification.status != "skipped"
        else "ViT cross-verification was not enabled for this run."
    )

    return ReportSections(
        executive_summary=(
            f"[{tone} • Focus: {focus_area}] The EuroSAT CNN classifies this satellite tile as "
            f"{land_cover.predicted_class} ({conf_pct}% confidence). {blip_caption}"
        ),
        land_cover_notes=(
            f"Primary land-cover class is {land_cover.predicted_class} at {conf_pct}% confidence"
            f"{f', followed by {top_alts}' if top_alts else ''}. {vit_note}"
        ),
        water_and_roads=(
            f"OpenCV HSV color segmentation measured {cv_metrics.water_pct:.2f}% blue-pixel "
            f"water proxy coverage and {cv_metrics.vegetation_pct:.2f}% green-pixel vegetation "
            f"proxy coverage. Canny edge density reached {edge_pct:.2f}% with a mean Sobel "
            f"magnitude of {cv_metrics.sobel_magnitude_mean:.2f} and vertical texture gradient "
            f"of {cv_metrics.vertical_texture_gradient:.2f}."
        ),
        risk_advisory=risk_line,
    )


def synthesize_report(
    land_cover: LandCoverPrediction,
    cv_metrics: CvMetrics,
    blip_caption: str,
    vit_verification: VitVerification,
    tone: str = "Technical Analyst",
    focus_area: str = "General Overview",
) -> GeospatialReportResponse:
    """Synthesize a 4-section JSON-grounded geospatial intelligence report."""
    system_msg, user_msg = _build_grounded_prompts(
        land_cover=land_cover,
        cv_metrics=cv_metrics,
        blip_caption=blip_caption,
        vit_verification=vit_verification,
        tone=tone,
        focus_area=focus_area,
    )

    if settings.llm_provider in {"gemini", "auto"}:
        gemini_result = _try_gemini(system_msg, user_msg)
        if gemini_result is not None:
            sections, model_name = gemini_result
            return GeospatialReportResponse(
                blip_caption=blip_caption,
                vit_verification=vit_verification,
                llm_model_used=model_name,
                generation_mode="llm",
                tone=tone,
                focus_area=focus_area,
                sections=sections,
            )

    if settings.llm_provider in {"transformers", "auto"}:
        qwen_result = _try_qwen_transformers(system_msg, user_msg)
        if qwen_result is not None:
            sections, model_name = qwen_result
            return GeospatialReportResponse(
                blip_caption=blip_caption,
                vit_verification=vit_verification,
                llm_model_used=model_name,
                generation_mode="llm",
                tone=tone,
                focus_area=focus_area,
                sections=sections,
            )

    sections = _build_template_sections(
        land_cover=land_cover,
        cv_metrics=cv_metrics,
        blip_caption=blip_caption,
        vit_verification=vit_verification,
        tone=tone,
        focus_area=focus_area,
    )
    return GeospatialReportResponse(
        blip_caption=blip_caption,
        vit_verification=vit_verification,
        llm_model_used="deterministic-template-fallback",
        generation_mode="template-fallback",
        tone=tone,
        focus_area=focus_area,
        sections=sections,
    )


def build_initial_report(
    image_rgb: np.ndarray,
    land_cover: LandCoverPrediction,
    cv_metrics: CvMetrics,
) -> GeospatialReportResponse:
    """Run BLIP captioning, optional ViT context check, and 4-section report generation."""
    caption = generate_blip_caption(image_rgb, land_cover.predicted_class)
    vit_verification = verify_with_vit(image_rgb, land_cover.predicted_class)
    return synthesize_report(
        land_cover=land_cover,
        cv_metrics=cv_metrics,
        blip_caption=caption,
        vit_verification=vit_verification,
    )
