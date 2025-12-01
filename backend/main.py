
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal, List, Dict, Any
from sklearn.datasets import load_iris, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import pandas as pd
import numpy as np
import uvicorn
import requests

app = FastAPI(
    title="Quantum-Hybrid ML Evaluation Platform API",
    description="Backend API for comparing classical vs quantum-inspired models on multiple datasets.",
    version="0.1.0",
)

# ---------- Data loading utilities ----------

def load_iris_dataset():
    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    # Convert to binary for ROC-AUC (class 0 vs others)
    y_binary = (y == 0).astype(int)
    return X, y_binary, "Iris (class 0 vs others)"

def load_breast_cancer_dataset():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    return X, y, "Breast Cancer (malignant vs benign)"

def load_wine_dataset():
    data = load_wine()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series((data.target == 0).astype(int), name="target")  # class 0 vs rest
    return X, y, "Wine (class 0 vs others)"

def load_heart_dataset():
    url = "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
    df = pd.read_csv(url)
    target_col = "target" if "target" in df.columns else "output"
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y, "Heart Disease (UCI)"

DATASET_LOADERS = {
    "iris": load_iris_dataset,
    "breast_cancer": load_breast_cancer_dataset,
    "wine": load_wine_dataset,
    "heart": load_heart_dataset,
}

# ---------- Request / Response models ----------

class EvaluateRequest(BaseModel):
    dataset: Literal["iris", "breast_cancer", "wine", "heart"]

class Metrics(BaseModel):
    accuracy: float
    f1: float
    roc_auc: float

class ModelReport(BaseModel):
    name: str
    metrics: Metrics

class EvaluateResponse(BaseModel):
    dataset_readable_name: str
    n_samples: int
    n_features: int
    classical: ModelReport
    quantum_inspired: ModelReport

# ---------- Core evaluation logic ----------

def build_classical_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ]
    )

def build_quantum_inspired_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("rff", RBFSampler(gamma=0.3, n_components=300, random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ]
    )

def evaluate_models(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    classical_model = build_classical_model()
    quantum_model = build_quantum_inspired_model()

    classical_model.fit(X_train, y_train)
    quantum_model.fit(X_train, y_train)

    y_pred_classical = classical_model.predict(X_test)
    y_proba_classical = classical_model.predict_proba(X_test)[:, 1]

    y_pred_quantum = quantum_model.predict(X_test)
    y_proba_quantum = quantum_model.predict_proba(X_test)[:, 1]

    classical_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred_classical)),
        "f1": float(f1_score(y_test, y_pred_classical)),
        "roc_auc": float(roc_auc_score(y_test, y_proba_classical)),
    }

    quantum_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred_quantum)),
        "f1": float(f1_score(y_test, y_pred_quantum)),
        "roc_auc": float(roc_auc_score(y_test, y_proba_quantum)),
    }

    return classical_metrics, quantum_metrics, X.shape

# ---------- API endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/datasets")
def list_datasets():
    return {
        "available_datasets": [
            {"id": k, "name": DATASET_LOADERS[k]()[2]}
            for k in DATASET_LOADERS
        ]
    }

@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest):
    if req.dataset not in DATASET_LOADERS:
        raise ValueError(f"Unknown dataset: {req.dataset}")

    X, y, readable_name = DATASET_LOADERS[req.dataset]()
    classical_metrics, quantum_metrics, shape = evaluate_models(X, y)

    response = EvaluateResponse(
        dataset_readable_name=readable_name,
        n_samples=int(shape[0]),
        n_features=int(shape[1]),
        classical=ModelReport(
            name="Classical Logistic Regression",
            metrics=Metrics(**classical_metrics),
        ),
        quantum_inspired=ModelReport(
            name="Quantum-Inspired RFF + Logistic Regression",
            metrics=Metrics(**quantum_metrics),
        ),
    )
    return response

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
