import streamlit as st
import pandas as pd
from datasets_search import SAMPLE_REGISTRY, load_sample
from preprocessing import detect_task_and_preprocess
from models import train_and_evaluate
from utils import plot_conf_mat, plot_roc_curve, display_score

st.set_page_config(page_title="AutoML — Metrics Demo", layout="wide")
st.title("AutoML — Metrics Demo (Accuracy, Confusion Matrix, ROC)")

st.sidebar.header("Dataset source")
mode = st.sidebar.radio("Choose:", ["Demo dataset (pick)", "Upload CSV"])

df = None
selected = None

if mode == "Demo dataset (pick)":
    opts = [f'{s["id"]} — {s["title"]}' for s in SAMPLE_REGISTRY]
    sel = st.sidebar.selectbox("Pick a demo dataset", opts)
    idx = opts.index(sel)
    selected = SAMPLE_REGISTRY[idx]
    st.sidebar.write(selected["short"])
    if st.sidebar.button("Load demo dataset"):
        df = load_sample(selected["id"])

elif mode == "Upload CSV":
    uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.sidebar.success("CSV loaded")

if df is None:
    st.info("Choose a demo dataset or upload a CSV to get started.")
    st.stop()

# If demo image id returned (string 'mnist'), handle image pipeline (placeholder)
if isinstance(df, str):
    st.info("Image dataset selected. Image training demo in Phase 2.")
    st.write("Dataset:", df)
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head(50))
st.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} cols")

# Detect task and preprocess (suggest target)
task_type, X_train, X_test, y_train, y_test, suggested_target, feature_names, cleaned_df = detect_task_and_preprocess(df)
st.info(f"Suggested target column: `{suggested_target}`. Change below if incorrect.")

target = st.text_input("Confirm/Change target column", value=suggested_target)

if st.button("Run AutoML (train & evaluate)"):
    try:
        task_type, X_train, X_test, y_train, y_test, _, feature_names, cleaned_df = detect_task_and_preprocess(df, target)
        result = train_and_evaluate(task_type, X_train, X_test, y_train, y_test)
        model = result["model"]
        acc = result.get("accuracy", None)
        y_pred = result.get("y_pred", None)
        y_proba = result.get("y_proba", None)

        display_score(acc, result["metric_name"] if "metric_name" in result else "Score")

        if y_pred is not None:
            st.subheader("Confusion Matrix")
            fig_cm = plot_conf_mat(y_test, y_pred)
            st.pyplot(fig_cm)

        if y_proba is not None and task_type == "classification":
            st.subheader("ROC Curve")
            fig_roc = plot_roc_curve(y_test, y_proba)
            st.pyplot(fig_roc)

    except Exception as e:
        st.error(f"Training/evaluation failed: {e}")
