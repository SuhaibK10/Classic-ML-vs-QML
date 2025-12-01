
# Quantum-Hybrid ML Evaluation Platform

This project is a **live web app + API** that compares a **classical machine learning model**
against a **quantum-inspired model** on several standard datasets.

- Backend: FastAPI (`backend/`)
- Frontend: Streamlit (`frontend/`)
- Models:
  - Classical: StandardScaler + Logistic Regression
  - Quantum-inspired: StandardScaler + Random Fourier Features + Logistic Regression

The quantum-inspired model imitates the idea of **quantum kernels** by using a
feature map (Random Fourier Features) before a simple classifier.

## Project Structure

```text
quantum_hybrid_ml_platform/
├── backend/
│   └── main.py          # FastAPI backend
├── frontend/
│   └── app.py           # Streamlit UI
├── requirements.txt
└── README.md
```

## How to Run Locally

1. Create and activate a virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the backend API:

```bash
cd backend
uvicorn main:app --reload
```

The backend will run on `http://localhost:8000`.

4. In a new terminal, start the Streamlit frontend:

```bash
cd frontend
streamlit run app.py
```

The app will open in your browser (usually at `http://localhost:8501`).

## Available Datasets

The backend exposes the following datasets:

- `iris`: Iris dataset (binary: class 0 vs others)
- `breast_cancer`: Breast Cancer Wisconsin dataset
- `wine`: Wine dataset (binary: class 0 vs others)
- `heart`: Heart Disease UCI dataset (downloaded from GitHub)

The `/datasets` endpoint returns human-readable names.

## API Endpoints

- `GET /health` — health check
- `GET /datasets` — list available datasets
- `POST /evaluate` — run evaluation on specified dataset

### Example `POST /evaluate` request body

```json
{
  "dataset": "heart"
}
```

### Example response (simplified)

```json
{
  "dataset_readable_name": "Heart Disease (UCI)",
  "n_samples": 303,
  "n_features": 13,
  "classical": {
    "name": "Classical Logistic Regression",
    "metrics": {
      "accuracy": 0.84,
      "f1": 0.86,
      "roc_auc": 0.90
    }
  },
  "quantum_inspired": {
    "name": "Quantum-Inspired RFF + Logistic Regression",
    "metrics": {
      "accuracy": 0.85,
      "f1": 0.87,
      "roc_auc": 0.91
    }
  }
}
```

## How This Relates to Quantum ML

In many **Quantum Machine Learning (QML)** approaches, data is encoded into a
high-dimensional **quantum Hilbert space** via a parameterized quantum circuit
(feature map), and then a simple classifier is trained on top.

This project uses **Random Fourier Features** to approximate a nonlinear kernel
before a Logistic Regression model. Conceptually, this is similar to quantum
kernel methods:

> feature map → richer representation → simple classifier.

This makes the project easy to run on classical hardware while still capturing
the core idea behind hybrid quantum-classical ML.

## Ideas for Extension

- Add a real quantum backend (Qiskit / PennyLane) and a toggle for "real quantum" vs "quantum-inspired".
- Allow users to upload their own datasets (CSV) and define target columns.
- Add visualization of ROC curves and confusion matrices.
- Add model explainability (e.g., SHAP values).
- Deploy the backend and frontend to cloud (Render, Railway, Streamlit Cloud, etc.).
