# Credit Card Fraud Detection — ML & Flask Web App

A machine learning and web application project for detecting fraudulent credit card transactions using **Logistic Regression** with class-weight balancing and custom probability thresholding, served via a **Flask** web interface.

Originally sourced from [`Alyan-khattak/AI_ML_Journey`](https://github.com/Alyan-khattak/AI_ML_Journey/tree/main/15.Machine_Learning_ML/1_SuperVised_Learning/2_Logistic_Regression/Credict_Fraud_Prediction) and configured with an aligned Python virtual environment, VS Code workspace settings, dependency pins, and web UI fixes. Forked from [`AreeshaKhan25/credit-fraud-prediction`](https://github.com/AreeshaKhan25/credit-fraud-prediction); this copy adds a redesigned, simpler web interface.

---

## Key Features

- **Imbalanced Classification Pipeline**: Handles extreme class imbalance (0.17% fraud across 284,807 transactions) using `class_weight="balanced"` and `StandardScaler` on `Amount` and `Time`.
- **Tuned Decision Threshold (`0.30`)**: Lowers the classification threshold from the default `0.50` to `0.30` to prioritize catching fraudulent transactions (90% fraud recall, 0.9679 ROC AUC).
- **Flask Web UI**: A light, responsive form (`templates/index.html`) for `Amount`, `Time` and optional `V1`–`V28`, and a result page (`templates/result.html`) showing the verdict, the fraud score and where it falls against the 30% flag line.
- **Demo helpers**: an *Average transaction* button fills in the dataset average, and *Adjust inputs* on the result page goes back to the form with your values still filled in.
- **Pre-trained Artifacts**: Ready-to-run serialized model, scaler, feature schema, and threshold in `models/`.
- **VS Code Ready**: Includes `.vscode/settings.json`, `.vscode/launch.json`, `.vscode/tasks.json`, and `.vscode/extensions.json` pre-wired to `.venv`.

---

## Model Performance Summary

Trained on the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (`284,807` total rows → `199,364` train / `85,443` stratified test):

| Metric | Basic Model (`threshold=0.5`) | Balanced Model (`class_weight="balanced"`, `threshold=0.3`) |
| --- | --- | --- |
| Accuracy | 99.91% | 97.86% |
| Fraud Recall | 0.61 (90 / 148 caught) | **0.90** (133 / 148 caught) |
| Frauds Missed | 58 / 148 | **15 / 148** (43 more frauds caught) |
| ROC AUC | — | **0.9679** |

### Reading the Result

- **Fraud score**: the model's fraud probability, shown rounded (e.g. `99%`; the exact value is in the details).
- **Verdict**: `Fraud` when the score is `30%` or more, otherwise `Legitimate`.
- At the `30%` line the model catches about 90% of fraud, but only about 3 to 7 of every 100 flagged transactions are actual fraud, so treat the score as a ranking, not a certainty.

---

## Project Structure

```text
credit-fraud-prediction/
├── .vscode/
│   ├── extensions.json          # Recommended Python, Debugpy, and Jupyter extensions
│   ├── launch.json              # VS Code F5 launch config for app.py
│   ├── settings.json            # Default .venv interpreter and Jupyter root
│   └── tasks.json               # Background Flask server task
├── models/
│   ├── balanced_model.pkl       # LogisticRegression (class_weight="balanced")
│   ├── basic_model.pkl          # Baseline LogisticRegression (no class_weight)
│   ├── features_columns.pkl     # Feature order: ['Time', 'V1'..'V28', 'Amount']
│   ├── scaler.pkl               # StandardScaler fitted on ['Amount', 'Time']
│   └── threshold.pkl            # Decision threshold (0.3)
├── static/
│   ├── app.css                  # Shared styles for both pages
│   └── fonts/                   # IBM Plex Sans and Source Serif 4, served locally (works offline)
├── templates/
│   ├── index.html               # Transaction input form
│   └── result.html              # Verdict, fraud score and 30% flag line
├── app.py                       # Flask server and inference pipeline
├── fraud_detection.ipynb        # End-to-end EDA, training, ROC/AUC & model export
├── requirements.txt             # Pinned Python dependencies (scikit-learn==1.8.0)
├── .gitignore
└── README.md
```

---

## Local Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/mehmoodul024-art/credit-fraud-prediction.git
cd credit-fraud-prediction
```

### 2. Create and Activate Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

> **Note:** `scikit-learn==1.8.0` matches the exact version used to serialize the `.pkl` models in `models/`.

```bash
pip install -r requirements.txt
```

---

## Running the Web App

### Option A: Terminal

```bash
python app.py
```

Open your browser and visit: **http://127.0.0.1:5000**

You can also customize the port using the `PORT` environment variable:

```powershell
$env:PORT=5050; python app.py
```

### Option B: VS Code

1. Open the `credit-fraud-prediction` folder in VS Code.
2. Confirm the selected Python interpreter is `.venv\Scripts\python.exe` (configured automatically via `.vscode/settings.json`).
3. Press **`F5`** (or open **Run and Debug → Run Fraud Detection Flask App**) to launch the server with debugging enabled.
4. Open **http://127.0.0.1:5000** in your browser.
5. To explore or re-run the analysis notebook, open `fraud_detection.ipynb` and choose the **`Python (Credit Fraud Prediction)`** / `.venv` kernel.

---

## Web Routes & Usage

| Route | Method | Description |
| --- | --- | --- |
| `/` | `GET` | Renders the empty transaction input form (`Amount`, `Time`, optional `V1`–`V28`). |
| `/` | `POST` | Renders the form pre-filled with posted values (used by *Adjust inputs* on the result page). |
| `/predict` | `POST` | Validates inputs, scales `Amount` and `Time`, orders features as `Time, V1..V28, Amount`, evaluates probability against the `0.3` threshold, and renders `result.html`. Invalid input re-renders the form with the error shown on the field. |

### Input Fields

- **Amount (`€`)**: Required, non-negative numeric value.
- **Time (`seconds`)**: Required, non-negative numeric value (seconds elapsed since the first transaction in the dataset).
- **V1 – V28**: Optional PCA-transformed features (default to `0.0`, the dataset average, if left blank).

If a value is missing or not a number, the form comes back with a message under that field, for example *"Enter an amount in euros, 0 or more."*

---

## Troubleshooting

- **Model unpickling version warning**: Ensure you are running inside `.venv` with `scikit-learn==1.8.0` installed (`pip install -r requirements.txt`).
- **Port 5000 already in use**: Run with another port, e.g., `$env:PORT=5050; python app.py`.
- **Re-running `fraud_detection.ipynb`**: Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) if you wish to re-train from scratch; the pre-trained `.pkl` models are already included for immediate web inference.
