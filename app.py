"""Flask interface for the trained credit card fraud screening model."""

import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)
MODEL_DIR = Path(__file__).resolve().parent / "models"

with (MODEL_DIR / "balanced_model.pkl").open("rb") as file:
    model = pickle.load(file)
with (MODEL_DIR / "scaler.pkl").open("rb") as file:
    scaler = pickle.load(file)
with (MODEL_DIR / "features_columns.pkl").open("rb") as file:
    feature_columns = pickle.load(file)
with (MODEL_DIR / "threshold.pkl").open("rb") as file:
    threshold = pickle.load(file)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    required_fields = {"amount": "Transaction amount", "time": "Elapsed time"}
    component_fields = {f"v{i}": f"Component {i} (V{i})" for i in range(1, 29)}
    show_components = any(request.form.get(field, "").strip() for field in component_fields)

    def invalid(field, message):
        return render_template(
            "index.html",
            error={"field": field, "message": message},
            show_components=show_components,
        )

    values = {}
    missing_components = 0
    for field, label in {**required_fields, **component_fields}.items():
        raw = request.form.get(field, "").strip()
        if not raw:
            if field in required_fields:
                return invalid(field, f"Enter a value for {label.lower()}.")
            missing_components += 1
            raw = "0"
        try:
            value = float(raw)
        except ValueError:
            return invalid(field, f"{label} must be a number.")
        if not math.isfinite(value):
            return invalid(field, f"{label} must be a finite number.")
        if field in required_fields and value < 0:
            return invalid(field, f"{label} must be zero or greater.")
        values[field] = value

    scaled_input = pd.DataFrame([[values["amount"], values["time"]]], columns=["Amount", "Time"])
    scaled_amount, scaled_time = scaler.transform(scaled_input)[0]
    components = [values[field] for field in component_fields]
    model_input = pd.DataFrame(
        [[scaled_time, *components, scaled_amount]], columns=feature_columns
    )
    fraud_score = model.predict_proba(model_input)[0][1]
    if not math.isfinite(fraud_score):
        return render_template(
            "index.html",
            scoring_error="The model could not score these values. Check them against the original dataset row.",
            show_components=show_components,
        )
    return render_template(
        "result.html",
        result={
            "flagged": fraud_score >= threshold,
            "score": f"{fraud_score * 100:.2f}",
            "cutoff": f"{threshold:.0%}",
            "amount": request.form["amount"].strip(),
            "time": request.form["time"].strip(),
            "missing_components": missing_components,
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
