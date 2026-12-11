"""
Flask web application for the Water Quality Prediction System.

Connects the water-themed dashboard frontend to the trained Decision Tree and
Random Forest models, validates user-submitted physicochemical parameters,
performs predictions in the exact training feature order, and presents
explanations, model comparison metrics, and Matplotlib visualizations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

PROJECT_INFO: dict[str, str] = {
    "title": "WATER QUALITY PREDICTION SYSTEM",
    "subtitle": "Water Quality Prediction System Using Machine Learning",
    "project_type": "Mini Project",
}

# Input specifications in exact training feature order.
INPUT_SPECS: list[dict[str, Any]] = [
    {
        "name": "ph",
        "label": "pH",
        "unit": "pH units",
        "min": 0.0,
        "max": 14.0,
        "step": "0.01",
        "placeholder": "e.g., 7.04",
        "group": "core",
        "description": "Acidity or alkalinity of water (0-14 scale; neutral is 7.0).",
        "reference_range": "6.5 - 8.5",
    },
    {
        "name": "Turbidity",
        "label": "Turbidity",
        "unit": "NTU",
        "min": 0.0,
        "max": 100.0,
        "step": "0.01",
        "placeholder": "e.g., 3.96",
        "group": "core",
        "description": "Cloudiness or haziness caused by suspended particles.",
        "reference_range": "<= 5.0 NTU",
    },
    {
        "name": "Hardness",
        "label": "Hardness",
        "unit": "mg/L",
        "min": 0.0,
        "max": 1000.0,
        "step": "0.01",
        "placeholder": "e.g., 196.97",
        "group": "core",
        "description": "Concentration of dissolved calcium and magnesium salts.",
        "reference_range": "50 - 300 mg/L",
    },
    {
        "name": "Conductivity",
        "label": "Conductivity",
        "unit": "uS/cm",
        "min": 0.0,
        "max": 5000.0,
        "step": "0.01",
        "placeholder": "e.g., 421.88",
        "group": "core",
        "description": "Electrical conductance indicating dissolved ionic content.",
        "reference_range": "<= 400 - 800 uS/cm",
    },
    {
        "name": "Solids",
        "label": "Total Dissolved Solids (TDS)",
        "unit": "ppm",
        "min": 0.0,
        "max": 100000.0,
        "step": "0.01",
        "placeholder": "e.g., 20927.83",
        "group": "core",
        "description": "Total dissolved minerals and salts (dataset column: Solids).",
        "reference_range": "Dataset range: 321 - 61,227 ppm",
    },
    {
        "name": "Chloramines",
        "label": "Chloramines",
        "unit": "ppm",
        "min": 0.0,
        "max": 50.0,
        "step": "0.01",
        "placeholder": "e.g., 7.13",
        "group": "additional",
        "description": "Disinfectant concentration used in public water systems.",
        "reference_range": "<= 4.0 - 10.0 ppm",
    },
    {
        "name": "Sulfate",
        "label": "Sulfate",
        "unit": "mg/L",
        "min": 0.0,
        "max": 1000.0,
        "step": "0.01",
        "placeholder": "e.g., 333.07",
        "group": "additional",
        "description": "Naturally occurring mineral anion present in water.",
        "reference_range": "129 - 481 mg/L (dataset)",
    },
    {
        "name": "Organic_carbon",
        "label": "Organic Carbon",
        "unit": "ppm",
        "min": 0.0,
        "max": 100.0,
        "step": "0.01",
        "placeholder": "e.g., 14.22",
        "group": "additional",
        "description": "Total organic matter dissolved in the water sample.",
        "reference_range": "2.2 - 28.3 ppm (dataset)",
    },
    {
        "name": "Trihalomethanes",
        "label": "Trihalomethanes",
        "unit": "ug/L",
        "min": 0.0,
        "max": 500.0,
        "step": "0.01",
        "placeholder": "e.g., 66.62",
        "group": "additional",
        "description": "Disinfection by-products formed when chlorine reacts with organics.",
        "reference_range": "<= 80 ug/L",
    },
]

SPEC_BY_NAME: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in INPUT_SPECS}


def load_artifacts() -> dict[str, Any]:
    """Load saved ML models, imputer, and evaluation metadata."""
    with (MODELS_DIR / "model_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "metadata": metadata,
        "imputer": joblib.load(MODELS_DIR / "imputer.pkl"),
        "decision_tree": joblib.load(MODELS_DIR / "decision_tree_model.pkl"),
        "random_forest": joblib.load(MODELS_DIR / "random_forest_model.pkl"),
        "best_model": joblib.load(MODELS_DIR / "best_model.pkl"),
    }


ARTIFACTS = load_artifacts()


def validate_inputs(raw_data: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    """Validate form or JSON inputs against required fields and numeric bounds."""
    parsed: dict[str, float] = {}
    errors: dict[str, str] = {}

    for feature in ARTIFACTS["metadata"]["feature_columns"]:
        spec = SPEC_BY_NAME[feature]
        raw_val = raw_data.get(feature)
        if raw_val is None or str(raw_val).strip() == "":
            errors[feature] = f"{spec['label']} is required."
            continue

        try:
            num_val = float(str(raw_val).strip())
        except ValueError:
            errors[feature] = f"{spec['label']} must be a valid number."
            continue

        if not math.isfinite(num_val):
            errors[feature] = f"{spec['label']} must be a finite number."
            continue

        if num_val < spec["min"] or num_val > spec["max"]:
            errors[feature] = (
                f"{spec['label']} must be between {spec['min']} and {spec['max']} {spec['unit']}."
            )
            continue

        parsed[feature] = num_val

    return parsed, errors


def build_parameter_notes(parsed: dict[str, float]) -> list[dict[str, str]]:
    """Generate simple, dataset-aware observations for key entered parameters."""
    stats = ARTIFACTS["metadata"]["feature_stats"]
    notes: list[dict[str, str]] = []

    ph_val = parsed["ph"]
    if 6.5 <= ph_val <= 8.5:
        notes.append({"parameter": "pH", "value": f"{ph_val:.2f}", "note": "Within typical neutral range (6.5 - 8.5)."})
    else:
        notes.append({"parameter": "pH", "value": f"{ph_val:.2f}", "note": "Outside the typical 6.5 - 8.5 neutral range."})

    turb_val = parsed["Turbidity"]
    if turb_val <= 5.0:
        notes.append({"parameter": "Turbidity", "value": f"{turb_val:.2f} NTU", "note": "Low-to-moderate turbidity (<= 5.0 NTU)."})
    else:
        notes.append({"parameter": "Turbidity", "value": f"{turb_val:.2f} NTU", "note": "Elevated turbidity (> 5.0 NTU)."})

    for key in ["Hardness", "Conductivity", "Solids", "Chloramines", "Sulfate", "Organic_carbon", "Trihalomethanes"]:
        spec = SPEC_BY_NAME[key]
        val = parsed[key]
        median_val = stats[key]["median"]
        relation = "above" if val > median_val else "at or below"
        notes.append(
            {
                "parameter": spec["label"],
                "value": f"{val:.2f} {spec['unit']}",
                "note": f"Value is {relation} the dataset median ({median_val:.2f} {spec['unit']}).",
            }
        )

    return notes


def run_prediction(parsed: dict[str, float]) -> dict[str, Any]:
    """Run imputation and prediction using the selected best model and comparison model."""
    metadata = ARTIFACTS["metadata"]
    feature_order: list[str] = metadata["feature_columns"]

    # Arrange inputs in a DataFrame with exact training feature names and order.
    feature_frame = pd.DataFrame([[parsed[col] for col in feature_order]], columns=feature_order)
    imputed_vector = ARTIFACTS["imputer"].transform(feature_frame)

    best_model = ARTIFACTS["best_model"]
    pred_class = int(best_model.predict(imputed_vector)[0])
    target_label = metadata["target_labels"][str(pred_class)]

    probabilities = best_model.predict_proba(imputed_vector)[0]
    prob_not_potable = round(float(probabilities[0]) * 100, 2)
    prob_potable = round(float(probabilities[1]) * 100, 2)
    confidence = prob_potable if pred_class == 1 else prob_not_potable

    dt_pred_class = int(ARTIFACTS["decision_tree"].predict(imputed_vector)[0])
    dt_target_label = metadata["target_labels"][str(dt_pred_class)]

    if pred_class == 1:
        summary_explanation = (
            f"Based on the pattern learned by the {metadata['best_model_name']} from the "
            f"Water Potability dataset, this sample matches Class 1 ('Potable') with "
            f"{confidence:.2f}% model confidence. Note: This statistical ML classification "
            f"does NOT prove water is safe for drinking; biological and laboratory testing "
            f"is always required."
        )
    else:
        summary_explanation = (
            f"Based on the pattern learned by the {metadata['best_model_name']} from the "
            f"Water Potability dataset, this sample matches Class 0 ('Not Potable') with "
            f"{confidence:.2f}% model confidence. One or more physicochemical measurements "
            f"resemble non-potable records in the training dataset."
        )

    return {
        "predicted_class": pred_class,
        "predicted_label": target_label,
        "confidence": confidence,
        "prob_not_potable": prob_not_potable,
        "prob_potable": prob_potable,
        "best_model_name": metadata["best_model_name"],
        "dt_predicted_class": dt_pred_class,
        "dt_predicted_label": dt_target_label,
        "summary_explanation": summary_explanation,
        "parameter_notes": build_parameter_notes(parsed),
        "entered_values": parsed,
    }


@app.context_processor
def inject_globals() -> dict[str, Any]:
    """Provide project info and model metadata to all templates."""
    return {
        "project": PROJECT_INFO,
        "metadata": ARTIFACTS["metadata"],
    }


@app.route("/")
def index():
    """Render the Home dashboard page."""
    return render_template("index.html", active_page="home")


@app.route("/about")
def about():
    """Render the About Project, Dataset, and Methodology page."""
    return render_template("about.html", active_page="about")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Display the input form (GET) or validate and predict water quality (POST)."""
    if request.method == "GET":
        return render_template(
            "prediction.html",
            active_page="predict",
            input_specs=INPUT_SPECS,
            form_values={},
            errors={},
        )

    raw_data = {spec["name"]: request.form.get(spec["name"], "") for spec in INPUT_SPECS}
    parsed, errors = validate_inputs(raw_data)

    if errors:
        return (
            render_template(
                "prediction.html",
                active_page="predict",
                input_specs=INPUT_SPECS,
                form_values=raw_data,
                errors=errors,
            ),
            400,
        )

    prediction_result = run_prediction(parsed)
    return render_template(
        "results.html",
        active_page="results",
        prediction=prediction_result,
        input_specs=INPUT_SPECS,
    )


@app.route("/results")
def results():
    """Render the Model Performance & Visualizations dashboard page."""
    return render_template(
        "results.html",
        active_page="results",
        prediction=None,
        input_specs=INPUT_SPECS,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON prediction endpoint with the same validation and model inference."""
    payload = request.get_json(silent=True) or {}
    parsed, errors = validate_inputs(payload)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    result = run_prediction(parsed)
    return jsonify({"ok": True, "prediction": result})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
