from typing import Any

import numpy as np
import pandas as pd

from app.schemas import FloodAssessmentResponse


def predict_flood_susceptibility(
    bundle: Any,
    elevation: float,
    slope: float,
    water_occurrence: float,
    landcover: int,
    flow_accumulation: float,
) -> FloodAssessmentResponse:
    if bundle.flood_model is None:
        raise RuntimeError("Flood model is not loaded.")

    if bundle.flood_preprocessor is None:
        raise RuntimeError("Flood preprocessor is not loaded.")

    # Keep the exact feature names and log1p transform used during training.
    features = pd.DataFrame(
        [
            {
                "elevation": elevation,
                "slope": slope,
                "water_occurrence": water_occurrence,
                "landcover": landcover,
                "flow_accumulation": flow_accumulation,
            }
        ]
    )
    features["flow_accumulation"] = np.log1p(features["flow_accumulation"])

    processed_features = np.asarray(
        bundle.flood_preprocessor.transform(features),
        dtype=np.float32,
    )
    if not np.all(np.isfinite(processed_features)):
        raise ValueError("Preprocessed flood features contain invalid values.")

    score = float(bundle.flood_model.predict(processed_features, verbose=0)[0][0])

    if not np.isfinite(score):
        raise ValueError("Flood model returned an invalid score.")

    score = float(np.clip(score, 0.0, 1.0))

    # Binary classification using the same 0.5 threshold as evaluation.
    prediction = (
        "Susceptible" if score >= 0.5 else "Not classified as susceptible"
    )

    return FloodAssessmentResponse(
        model_score=round(score, 4),
        prediction=prediction,
    )
