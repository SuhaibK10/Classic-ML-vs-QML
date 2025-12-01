
import streamlit as st
import requests
import pandas as pd

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Quantum-Hybrid ML Evaluation Platform",
    page_icon="⚛️",
    layout="centered"
)

st.title("⚛️ Quantum-Hybrid ML Evaluation Platform")
st.write(
    """
Compare **classical** and **quantum-inspired** machine learning models
across different datasets, all from your browser.

This app talks to a FastAPI backend that:
- Loads a dataset
- Trains a classical Logistic Regression model
- Trains a quantum-inspired model using Random Fourier Feature maps
- Returns evaluation metrics (Accuracy, F1, ROC-AUC)
"""
)

# Check backend health
try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    st.success("Backend is running ✅")
except Exception as e:
    st.error(
        "Cannot reach backend at "
        f"{API_URL}. Make sure you started it with:\n\n"
        "`uvicorn backend.main:app --reload`"
    )
    st.stop()

# Fetch datasets
datasets_resp = requests.get(f"{API_URL}/datasets").json()
dataset_options = datasets_resp.get("available_datasets", [])

st.sidebar.header("Configuration")
dataset_map = {d["name"]: d["id"] for d in dataset_options}
dataset_name = st.sidebar.selectbox(
    "Choose dataset", list(dataset_map.keys())
)

if st.sidebar.button("Run Evaluation"):
    with st.spinner("Evaluating models..."):
        payload = {"dataset": dataset_map[dataset_name]}
        resp = requests.post(f"{API_URL}/evaluate", json=payload).json()

    st.subheader(f"Dataset: {resp['dataset_readable_name']}")
    st.write(f"Samples: {resp['n_samples']} | Features: {resp['n_features']}")

    col1, col2 = st.columns(2)

    classical = resp["classical"]
    quantum = resp["quantum_inspired"]

    with col1:
        st.markdown("### 🧮 Classical Model")
        st.write(classical["name"])
        st.write(f"- Accuracy: {classical['metrics']['accuracy']*100:.2f}%")
        st.write(f"- F1-score: {classical['metrics']['f1']:.3f}")
        st.write(f"- ROC-AUC: {classical['metrics']['roc_auc']:.3f}")

    with col2:
        st.markdown("### ⚛️ Quantum-Inspired Model")
        st.write(quantum["name"])
        st.write(f"- Accuracy: {quantum['metrics']['accuracy']*100:.2f}%")
        st.write(f"- F1-score: {quantum['metrics']['f1']:.3f}")
        st.write(f"- ROC-AUC: {quantum['metrics']['roc_auc']:.3f}")

    st.markdown("---")
    st.markdown("### Interpretation")
    st.write(
        """
The **classical model** is a standard Logistic Regression with feature scaling.

The **quantum-inspired model** first maps features into a richer space using
Random Fourier Features (a kernel approximation technique), then applies
Logistic Regression. This is conceptually similar to **quantum kernel methods**,
where quantum circuits act as feature maps before a simple classifier.

This platform is designed to explore when such richer feature maps help,
and when classical models are already sufficient.
"""
    )
else:
    st.info("Select a dataset and click **Run Evaluation** to begin.")
