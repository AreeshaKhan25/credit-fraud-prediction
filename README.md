# Credit Card Fraud Detection — ML & Flask Web App

A machine learning and web application project for detecting fraudulent credit card transactions using **Logistic Regression** with class-weight balancing and custom probability thresholding, served via a **Flask** web interface.

Originally sourced from [`Alyan-khattak/AI_ML_Journey`](https://github.com/Alyan-khattak/AI_ML_Journey/tree/main/15.Machine_Learning_ML/1_SuperVised_Learning/2_Logistic_Regression/Credict_Fraud_Prediction) and configured with an aligned Python virtual environment, VS Code workspace settings, dependency pins, and web UI fixes.

---

## Key Features

- **Imbalanced Classification Pipeline**: Handles extreme class imbalance (0.17% fraud across 284,807 transactions) using `class_weight="balanced"` and `StandardScaler` on `Amount` and `Time`.
- **Tuned Decision Threshold (`0.30`)**: Lowers the classification threshold from the default `0.50` to `0.30` to prioritize catching fraudulent transactions (90% fraud recall, 0.9679 ROC AUC).
- **Flask web interface**: Enter the transaction amount and elapsed time, optionally supply anonymized PCA values, and compare the fraud score with the review cutoff.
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
├── templates/
│   ├── index.html               # Transaction input form UI
│   └── result.html              # Screening score and review decision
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
git clone https://github.com/AreeshaKhan25/credit-fraud-prediction.git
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
| `/` | `GET` | Renders the transaction input form (`Amount`, `Time`, optional `V1`–`V28`). |
| `/predict` | `POST` | Validates inputs, scales `Amount` and `Time`, orders features as `Time, V1..V28, Amount`, evaluates probability against the `0.3` threshold, and renders `result.html`. |

### Input Fields

- **Transaction amount** (dataset column: Amount): Required, non-negative number. Use the amount as recorded in the dataset.
- **Elapsed time (seconds)** (dataset column: Time): Required, non-negative number of seconds since the first transaction in the dataset.
- **Anonymized principal components 1–28** (dataset columns: V1–V28): Optional numbers from the matching columns. The original variables behind the components are anonymized. Blanks use zero, and the result identifies the score as a demo estimate.

The result shows whether the model score meets the review cutoff.

---

## Demo & Dummy Test Data

Use these verified test inputs in the web form (`http://127.0.0.1:5000/`) to demonstrate different outcomes:

| Case | Transaction amount | Elapsed time (seconds) | Optional anonymized features (`V1`–`V28`) | Fraud Score | Outcome |
| --- | --- | --- | --- | --- | --- |
| **Normal Purchase** | `25.50` | `1200` | Leave all blank (`0`) | `3.79%` | **Not flagged** |
| **Borderline (Crosses 30% Cutoff)** | `250.00` | `25000` | `V14 = -1.35` (rest blank) | `36.13%` | **Flagged for review** |
| **Clear Fraud Pattern** | `120.00` | `5000` | `V4 = 5`, `V10 = -6`, `V12 = -8`, `V14 = -9` | `100.0%` | **Flagged for review** |
| **Micro-Test Fraud** | `9.25` | `18500` | `V4 = 3.8`, `V11 = 4.2`, `V12 = -6.5`, `V14 = -7.8`, `V17 = -5` | `100.0%` | **Flagged for review** |

### Why These `V1`–`V28` Values Are Used

- **Privacy via PCA**: `V1`–`V28` are anonymized Principal Component Analysis (PCA) features representing hidden transaction behavior (location, device, merchant, spending patterns) without exposing private customer details.
- **Normal vs. Anomaly**: Normal behavior is centered near `0` (leaving them blank defaults to `0`, giving **Not flagged**). Large shifts away from `0` indicate anomalous behavior.
- **Strongest Model Weights**: In `models/balanced_model.pkl`, `V10` (`-1.631`), `V14` (`-1.378`), and `V12` (`-1.123`) have negative weights (negative inputs push fraud probability up), while `V4` (`+1.164`) has a positive weight (positive inputs push fraud probability up).

---

## Frontend motion

The Flask app serves a checked-in animation bundle. To rebuild it after editing the motion source, run npm ci and npm run build:motion. The form and results also work with JavaScript disabled and respect the device's reduced-motion setting.

## Troubleshooting

- **Model unpickling version warning**: Ensure you are running inside `.venv` with `scikit-learn==1.8.0` installed (`pip install -r requirements.txt`).
- **Port 5000 already in use**: Run with another port, e.g., `$env:PORT=5050; python app.py`.
- **Re-running `fraud_detection.ipynb`**: Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) if you wish to re-train from scratch; the pre-trained `.pkl` models are already included for immediate web inference.
