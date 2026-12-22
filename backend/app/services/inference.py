import io
from pathlib import Path
from typing import Any, cast

import joblib
import keras
import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from app.schemas import ClassProbability, LandCoverPrediction

for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)

# This order must exactly match the class order used during CNN training.
EUROSAT_CLASSES: list[str] = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

MAX_PIXELS = 4096 * 4096


class ModelBundle:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self.cnn_model: keras.Model | None = None
        self.flood_model: keras.Model | None = None
        self.flood_preprocessor: Any = None

    def load(self) -> None:
        cnn_path = self.models_dir / "eurosat_cnn.keras"
        flood_model_path = self.models_dir / "flood_susceptibility_mlp.keras"
        preprocessor_path = self.models_dir / "flood_preprocessor.pkl"

        if not cnn_path.exists():
            raise FileNotFoundError(f"Missing CNN model: {cnn_path}")

        if not flood_model_path.exists():
            raise FileNotFoundError(f"Missing flood model: {flood_model_path}")

        if not preprocessor_path.exists():
            raise FileNotFoundError(
                f"Missing flood preprocessor: {preprocessor_path}"
            )

        self.cnn_model = cast(keras.Model, keras.models.load_model(cnn_path))
        self.flood_model = cast(
            keras.Model, keras.models.load_model(flood_model_path)
        )
        self.flood_preprocessor = joblib.load(preprocessor_path)


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Only JPEG, PNG, or WebP images are accepted.")
            if img.width * img.height > MAX_PIXELS:
                raise ValueError("Image resolution exceeds 16 megapixels.")
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
    ) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc


def _infer_cnn_input_size(cnn_model: keras.Model) -> tuple[int, int]:
    shape = cnn_model.input_shape

    if isinstance(shape, list):
        shape = shape[0]

    height = shape[1] if shape[1] is not None else 64
    width = shape[2] if shape[2] is not None else 64

    return int(height), int(width)


def predict_land_cover(
    bundle: ModelBundle,
    image_rgb: np.ndarray,
    top_k: int = 3,
) -> LandCoverPrediction:
    if bundle.cnn_model is None:
        raise RuntimeError("CNN model is not loaded.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if image_rgb.std(axis=(0, 1)).max() < 5.0:
        raise ValueError("Image is blank or nearly uniform.")

    target_h, target_w = _infer_cnn_input_size(bundle.cnn_model)

    pil_img = Image.fromarray(image_rgb).resize(
        (target_w, target_h),
        Image.Resampling.BILINEAR,
    )

    arr = np.asarray(pil_img, dtype=np.float32)
    arr = keras.applications.mobilenet_v2.preprocess_input(arr)
    batch = np.expand_dims(arr, axis=0)

    probs = bundle.cnn_model.predict(batch, verbose=0)[0]
    probs = np.asarray(probs, dtype=np.float64)

    if probs.ndim != 1 or len(probs) != len(EUROSAT_CLASSES):
        raise ValueError("CNN output does not match the EuroSAT classes.")

    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("CNN returned invalid prediction values.")

    total = float(np.sum(probs))
    if total <= 0:
        raise ValueError("CNN returned invalid probabilities.")

    probs = probs / total
    sorted_indices = np.argsort(probs)[::-1]

    top_items: list[ClassProbability] = [
        ClassProbability(
            label=EUROSAT_CLASSES[idx],
            probability=round(float(probs[idx]), 4),
        )
        for idx in sorted_indices[: min(top_k, len(EUROSAT_CLASSES))]
    ]

    best_idx = int(sorted_indices[0])

    return LandCoverPrediction(
        predicted_class=EUROSAT_CLASSES[best_idx],
        confidence=round(float(probs[best_idx]), 4),
        top_k=top_items,
    )
