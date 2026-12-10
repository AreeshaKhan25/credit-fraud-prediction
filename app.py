"""
Credit Card Fraud Detection — Flask App

Folder Structure :
    credit-fraud-prediction/
    ├── app.py                <- this file
    ├── models/
    │   ├── balanced_model.pkl
    │   ├── basic_model.pkl
    │   ├── scaler.pkl
    │   ├── features_columns.pkl
    │   └── threshold.pkl
    └── templates/
        ├── index.html
        └── result.html

Run : python app.py
"""

from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np
import os
import sys

# Ensure emoji console prints work cleanly on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# always load models relative to where app.py is located
# not relative to where you run the command from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def model_path(filename):
    return os.path.join(BASE_DIR, "models", filename)
app = Flask(__name__)


# ---------------- Load Models ----------------
# load once when app starts — not on every request

with open(model_path("balanced_model.pkl"),   "rb") as f: model           = pickle.load(f)
with open(model_path("scaler.pkl"),           "rb") as f: scaler          = pickle.load(f)
with open(model_path("features_columns.pkl"), "rb") as f: feature_columns = pickle.load(f)
with open(model_path("threshold.pkl"),        "rb") as f: threshold       = pickle.load(f)


print("✅ All models loaded")
print("Features expected :", feature_columns)
print("Threshold         :", threshold)

# the five PCA features the model weighs most, and which direction looks like fraud
_v = [(c, w) for c, w in zip(feature_columns, model.coef_[0]) if c.startswith("V")]
STRONG = [{"name": c.lower(), "label": c,
           "hint": "Lower looks more like fraud" if w < 0 else "Higher looks more like fraud"}
          for c, w in sorted(_v, key=lambda p: -abs(p[1]))[:5]]
OTHERS = [c.lower() for c, _ in _v if c.lower() not in {s["name"] for s in STRONG}]


@app.context_processor
def inject_features():
    return {"strong": STRONG, "others": OTHERS}


# ---------------- Validation ----------------
def validate_input(data):
    """Return (ok, field, message); field names the input to mark invalid."""

    checks = [("amount", "an amount in euros"), ("time", "the time in seconds")]
    for field, what in checks:
        raw = data.get(field, "").strip()
        if raw == "":
            return False, field, f"Enter {what}, 0 or more."
        try:
            if float(raw) < 0:
                return False, field, f"Enter {what}, 0 or more."
        except ValueError:
            return False, field, f"Enter {what} as a number."

    for i in range(1, 29):
        raw = data.get(f"v{i}", "").strip()
        if raw:
            try:
                float(raw)
            except ValueError:
                return False, f"v{i}", f"V{i} must be a number, or left blank for 0."

    return True, None, None


# ---------------- Risk Level ----------------
def get_risk_level(probability):
    if probability < 0.1:
        return "Very Low",  "🟢"
    elif probability < 0.3:
        return "Low",       "🟡"
    elif probability < 0.5:
        return "Medium",    "🟠"
    elif probability < 0.7:
        return "High",      "🔴"
    else:
        return "Very High", "🚨"


# ---------------- Home — Form ----------------
# POST comes from "Adjust inputs" on the result page and refills the form
@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")


# ---------------- Predict ----------------
@app.route("/predict", methods=["POST"])
def predict():

    # get form data
    data = request.form.to_dict()

    # validate
    valid, field, error = validate_input(data)
    if not valid:
        return render_template("index.html", error=error, error_field=field), 400

    try:
        # get amount and time from form
        amount = float(data["amount"])
        time   = float(data["time"])

        # get V1-V28 from form — default to 0 if not provided
        v_features = []
        for i in range(1, 29):
            val = data.get(f"v{i}", "").strip()
            v_features.append(float(val) if val else 0.0)

        # scale Amount and Time — same scaler fitted on training data
        scaled_df = pd.DataFrame([[amount, time]], columns=["Amount", "Time"])
        scaled = scaler.transform(scaled_df)
        amount_scaled = scaled[0][0]
        time_scaled   = scaled[0][1]

        # build feature DataFrame in same column order as training
        # order : Time, V1-V28, Amount
        input_df = pd.DataFrame(
            [[time_scaled] + v_features + [amount_scaled]],
            columns=feature_columns,
        )

        # predict probability of fraud (class 1)
        fraud_prob  = model.predict_proba(input_df)[0][1]

        # apply threshold — not default 0.5
        prediction  = int(fraud_prob >= threshold)

        # risk level
        risk_level, risk_icon = get_risk_level(fraud_prob)

        # why: logistic regression log-odds = intercept + sum(coef * input)
        contribs = model.coef_[0] * input_df.values[0]
        raw = [time] + v_features + [amount]
        baseline = float(model.intercept_[0])
        total = baseline + float(contribs.sum())
        order = sorted((i for i in range(len(contribs)) if abs(contribs[i]) >= 0.005),
                       key=lambda i: -abs(contribs[i]))[:6]
        rest = float(sum(contribs[i] for i in range(len(contribs)) if i not in order))
        rest_count = sum(1 for i in range(len(contribs)) if i not in order and abs(contribs[i]) >= 0.005)

        # waterfall on one fixed log-odds axis so bars compare across results
        lo, hi = -10.0, 10.0
        pos = lambda v: round((min(max(v, lo), hi) - lo) / (hi - lo) * 100, 2)
        steps, run = [], baseline
        rows = [(feature_columns[i], raw[i], float(contribs[i])) for i in order]
        if abs(rest) >= 0.005:
            rows.append((f"{rest_count} other features", None, rest))
        for name, value, effect in rows:
            start, run = run, run + effect
            steps.append({
                "name"  : name,
                "value" : value,
                "effect": round(effect, 2),
                "left"  : pos(min(start, run)),
                "width" : max(round(pos(max(start, run)) - pos(min(start, run)), 2), 0.4),
            })
        if abs(rest) < 0.005:
            run += rest  # too small to draw, still part of the sum
        assert abs(run - total) < 1e-6  # the rows must add up to the model's own score

        score = float(fraud_prob) * 100
        entered = [(f"V{i+1}", v) for i, v in enumerate(v_features) if v != 0]

        # result dict
        result = {
            "prediction"  : prediction,
            "label"       : "Fraud" if prediction == 1 else "Legitimate",
            "probability" : round(score, 2),
            "score_text"  : "<1%" if score < 1 else ">99%" if score > 99 else f"{round(score)}%",
            "threshold"   : round(threshold * 100, 1),
            "risk_level"  : risk_level,
            "amount"      : amount,
            "time"        : time,
            "time_text"   : f"{int(time // 3600)} h {int(time % 3600 // 60)} min",
            "entered"     : entered,
            "steps"       : steps,
            "baseline"    : round(baseline, 2),
            "baseline_pos": pos(baseline),
            "total"       : round(total, 2),
            "total_pos"   : pos(total),
            "flag_logodds": round(float(np.log(threshold / (1 - threshold))), 2),
            "flag_pos"    : pos(float(np.log(threshold / (1 - threshold)))),
            "axis"        : [{"v": v, "pos": pos(v)} for v in range(-10, 11, 5)],
            "form"        : data,
        }

        return render_template("result.html", result=result)

    except Exception:
        app.logger.exception("Scoring failed")
        return render_template("index.html",
                               error="The model could not score this transaction. Check the values and try again."), 500


# ---------------- Run ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)