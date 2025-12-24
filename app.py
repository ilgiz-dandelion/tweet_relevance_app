import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

from sklearn.metrics import precision_recall_curve, f1_score, precision_score, recall_score

st.set_page_config(page_title="Tweet Relevance Predictor", layout="wide")

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "xgb_best.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
FEATS_PATH = BASE_DIR / "feature_names.pkl"

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATS_PATH)
    return model, scaler, feature_names

model, scaler, feature_names = load_artifacts()

st.title("Tweet Relevance Predictor")


with st.sidebar:
    st.header("Settings")

    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01)
    hi_conf = st.slider("High-confidence Relevant (>=)", 0.50, 0.99, 0.85, 0.01)

    show_top = st.number_input("Rows to preview", min_value=5, max_value=500, value=20, step=5)

    st.divider()
    st.caption("Tip: Upload once, then play with thresholds without re-uploading.")
    clear_btn = st.button("Clear uploaded dataset")


if "df_uploaded" not in st.session_state:
    st.session_state.df_uploaded = None
if "out_cached" not in st.session_state:
    st.session_state.out_cached = None  # store proba + base out
if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None

if clear_btn:
    st.session_state.df_uploaded = None
    st.session_state.out_cached = None
    st.session_state.uploaded_name = None
    st.rerun()


uploaded = st.file_uploader("Upload CSV with features", type=["csv"])

if uploaded is not None:
    if (st.session_state.df_uploaded is None) or (st.session_state.uploaded_name != uploaded.name):
        df = pd.read_csv(uploaded)
        st.session_state.df_uploaded = df
        st.session_state.uploaded_name = uploaded.name
        st.session_state.out_cached = None  # reset cached predictions

if st.session_state.df_uploaded is None:
    st.info("Upload a CSV to get predictions. The CSV must contain the same feature columns used in training.")
    st.caption(f"Expected columns count: {len(feature_names)}")
    with st.expander("Show expected columns"):
        st.write(feature_names)
    st.stop()

df = st.session_state.df_uploaded

st.subheader("Uploaded data preview")
st.caption(f"Loaded dataset: **{st.session_state.uploaded_name}**  • rows={len(df):,} • cols={df.shape[1]}")
st.dataframe(df.head(show_top), use_container_width=True)


missing = [c for c in feature_names if c not in df.columns]
extra = [c for c in df.columns if c not in feature_names]

if missing:
    st.error(f"Missing required columns ({len(missing)}): {missing[:30]}" + (" ..." if len(missing) > 30 else ""))
    st.stop()

if extra:
    with st.expander(f"Extra columns in your CSV ({len(extra)})"):
        st.write(extra)


if st.session_state.out_cached is None:
    X = df[feature_names].copy()

    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce")

    if X.isna().any().any():
        st.warning("Some feature values became NaN after conversion to numeric. Filling NaN with 0 for inference.")
        X = X.fillna(0)

    Xs = scaler.transform(X)
    proba = model.predict_proba(Xs)[:, 1]

    base_out = df.copy()
    base_out["proba_relevant"] = proba
    st.session_state.out_cached = base_out

base_out = st.session_state.out_cached


out = base_out.copy()
out["pred_relevant"] = (out["proba_relevant"] >= threshold).astype(int)

out["high_conf_relevant"] = (out["proba_relevant"] >= hi_conf).astype(int)


st.subheader("Predictions")

def highlight_rows(row):
    if row["high_conf_relevant"] == 1:
        return ["background-color: #DFF6DD"] * len(row)  # soft green
    return [""] * len(row)

display_cols = list(out.columns)  # keep all
styled = out.head(show_top).style.apply(highlight_rows, axis=1)

st.dataframe(styled, use_container_width=True)


col1, col2, col3, col4 = st.columns(4)
col1.metric("Predicted Relevant", int(out["pred_relevant"].sum()))
col2.metric("Predicted Not Relevant", int((out["pred_relevant"] == 0).sum()))
col3.metric("High-confidence Relevant", int(out["high_conf_relevant"].sum()))
col4.metric("Mean P(Relevant)", float(np.mean(out["proba_relevant"])))

st.subheader("Precision–Recall vs threshold")

possible_target_cols = ["y", "label", "target", "is_relevant", "relevant", "y_true"]
target_col = None
for c in possible_target_cols:
    if c in df.columns:
        target_col = c
        break

if target_col is None:
    st.info(
        "To plot Precision/Recall vs threshold, add a ground-truth column to your CSV "
        "(e.g., `y_true` with 0/1). Right now I only have probabilities."
    )
else:
    y_true = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).values
    p = out["proba_relevant"].values

    thresholds_grid = np.linspace(0.05, 0.95, 91)
    precs, recs, f1s = [], [], []

    for t in thresholds_grid:
        y_pred = (p >= t).astype(int)
        precs.append(precision_score(y_true, y_pred, zero_division=0))
        recs.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    best_idx = int(np.argmax(f1s))
    best_t = float(thresholds_grid[best_idx])

    st.caption(
        f"Detected ground truth column: **{target_col}**. "
        f"Best threshold by F1 (on this uploaded file): **{best_t:.3f}**"
    )

    fig = plt.figure(figsize=(8, 4))
    plt.plot(thresholds_grid, precs, label="Precision")
    plt.plot(thresholds_grid, recs, label="Recall")
    plt.plot(thresholds_grid, f1s, label="F1")
    plt.axvline(threshold, linestyle="--", label=f"Current threshold = {threshold:.2f}")
    plt.axvline(best_t, linestyle=":", label=f"Best F1 threshold = {best_t:.3f}")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision / Recall / F1 vs Threshold")
    plt.legend()
    st.pyplot(fig)


csv_bytes = out.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download predictions CSV",
    data=csv_bytes,
    file_name="predictions.csv",
    mime="text/csv"
)

with st.expander("Notes"):
    st.write(
        "This app caches the uploaded dataset and predicted probabilities in memory (session_state), "
        "so you can change thresholds without re-uploading. "
        "Green rows = high-confidence Relevant (proba >= High-confidence slider)."
    )
