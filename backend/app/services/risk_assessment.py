
import numpy as np
import pandas as pd

from app.schemas import FloodAssessmentResponse


def predict_flood_susceptibility(
    bundle,
    elevation: float,
    slope: float,
    water_occurrence: float,
    landcover: int,
    flow_accumulation: float
) -> FloodAssessmentResponse:

    if bundle.flood_model is None:
        raise RuntimeError("Flood model is not loaded.")

    if bundle.flood_preprocessor is None:
        raise RuntimeError("Flood preprocessor is not loaded.")

    # Keep the same feature names used during training.
    features = pd.DataFrame([{
        "elevation": elevation,
        "slope": slope,
        "water_occurrence": water_occurrence,
        "landcover": landcover,
        "flow_accumulation": flow_accumulation
    }])

    # Apply the exact preprocessing pipeline used during training.
    features["flow_accumulation"] = np.log1p(
        features["flow_accumulation"]
    )

    processed_features = bundle.flood_preprocessor.transform(
        features
    )

    processed_features = processed_features.astype("float32")

    # Get the MLP output.
    score = float(
        bundle.flood_model.predict(
            processed_features,
            verbose=0
        )[0][0]
    )

    if not np.isfinite(score):
        raise ValueError("Flood model returned an invalid score.")

    # Binary classification using the same 0.5 threshold as evaluation.
    prediction = (
        "Susceptible" if score >= 0.5
        else "Not classified as susceptible"
    )

    return FloodAssessmentResponse(
        model_score=round(score, 4),
        prediction=prediction
    )
