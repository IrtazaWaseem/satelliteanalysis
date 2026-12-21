import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BACKEND_DIR / "models"

# Load backend/.env regardless of the working directory used to launch Uvicorn.
load_dotenv(BACKEND_DIR / ".env", override=False)

# --- Local Keras / Sklearn Artifacts ---
EUROSAT_CNN_FILE = "eurosat_cnn.keras"
FLOOD_MLP_FILE = "flood_susceptibility_mlp.keras"
FLOOD_PREPROCESSOR_FILE = "flood_preprocessor.pkl"

# --- Vision-Language & Optional Local HF Models ---
BLIP_MODEL_ID = "Salesforce/blip-image-captioning-base"
VIT_MODEL_ID = "google/vit-base-patch16-224"
HF_LLM_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

# --- Gemini API Model Presets (edit default model here or via GEMINI_MODEL in .env) ---
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

GEMINI_MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "gemini-3.5-flash-lite": {
        "thinking_level": "minimal",
        "max_output_tokens": 2048,
        "min_thinking_allowed": True,
    },
    "gemini-3.8-flash": {
        "thinking_level": "low",
        "max_output_tokens": 4096,
        "min_thinking_allowed": False,
    },
    "gemini-4-hydrogen": {
        "thinking_level": "low",
        "max_output_tokens": 4096,
        "min_thinking_allowed": False,
    },
    "gemini-helium": {
        "thinking_level": "minimal",
        "max_output_tokens": 4096,
        "min_thinking_allowed": True,
    },
}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _clean_api_key(raw: str | None) -> str:
    value = (raw or "").strip()
    if value in {"", "your_gemini_api_key_here"}:
        return ""
    return value


def _resolve_thinking_level(model_id: str, override: str | None) -> str:
    preset = GEMINI_MODEL_PRESETS.get(model_id, {})
    default_level = str(preset.get("thinking_level", "low"))
    level = (override or "").strip().lower() or default_level
    min_allowed = bool(preset.get("min_thinking_allowed", False))
    if level == "minimal" and not min_allowed:
        return "low"
    return level


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    max_upload_size_bytes: int
    allowed_origins: list[str]
    allow_credentials: bool

    # LLM / Reporting settings
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    gemini_thinking_level: str
    gemini_max_output_tokens: int

    # Optional Hugging Face models
    enable_hf_vision: bool
    enable_vit: bool
    blip_model_id: str
    vit_model_id: str
    hf_llm_model_id: str

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)


def load_settings() -> Settings:
    raw_cors = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    allowed_origins = [
        origin.strip() for origin in raw_cors.split(",") if origin.strip()
    ]

    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if not gemini_model:
        gemini_model = DEFAULT_GEMINI_MODEL

    preset = GEMINI_MODEL_PRESETS.get(gemini_model, {})
    thinking_level = _resolve_thinking_level(
        gemini_model, os.getenv("GEMINI_THINKING_LEVEL")
    )
    max_output_tokens = int(preset.get("max_output_tokens", 4096))

    api_key = _clean_api_key(
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    )

    return Settings(
        models_dir=MODELS_DIR,
        max_upload_size_bytes=10 * 1024 * 1024,
        allowed_origins=allowed_origins,
        allow_credentials="*" not in allowed_origins,
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        gemini_api_key=api_key,
        gemini_model=gemini_model,
        gemini_thinking_level=thinking_level,
        gemini_max_output_tokens=max_output_tokens,
        enable_hf_vision=_env_flag("ENABLE_HF_VISION", default=False),
        enable_vit=_env_flag("ENABLE_VIT", default=False),
        blip_model_id=os.getenv("BLIP_MODEL_ID", BLIP_MODEL_ID).strip(),
        vit_model_id=os.getenv("VIT_MODEL_ID", VIT_MODEL_ID).strip(),
        hf_llm_model_id=os.getenv("HF_LLM_MODEL", HF_LLM_MODEL_ID).strip(),
    )


settings = load_settings()
