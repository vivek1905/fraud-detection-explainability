"""Fraud Inspector — Streamlit dashboard with SHAP explanations."""

import streamlit as st
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fraud Inspector", layout="wide")

THRESHOLD = 0.024
DROP_COLS = ["fraud_probability", "actual_fraud", "flagged"]


@st.cache_resource
def load_model():
    model = xgb.XGBClassifier()
    model.load_model("models/xgb_fraud_model.json")
    return model


@st.cache_data
def load_data():
    return pd.read_csv("data/processed/scored_transactions.csv")


@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)


model = load_model()
df = load_data()
explainer = get_explainer(model)
feature_cols = [c for c in df.columns if c not in DROP_COLS]

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Transaction Inspector"])

# --- Overview page ---
if page == "Overview":
    st.title("Portfolio Overview")
    total = len(df)
    flagged = int(df["flagged"].sum())
    col1, col2, col3 = st.columns(3)
    col1.metric("Transactions scored", f"{total:,}")
    col2.metric("Flagged as fraud", f"{flagged:,}")
    col3.metric("Flag rate", f"{flagged/total*100:.1f}%")
    st.subheader("Fraud probability distribution")
    st.bar_chart(df["fraud_probability"].round(2).value_counts().sort_index())

# --- Transaction Inspector page ---
elif page == "Transaction Inspector":
    st.title("Transaction Inspector")
    idx = st.number_input(
        "Transaction row", min_value=0, max_value=len(df) - 1, value=0, step=1
    )
    row = df.iloc[int(idx)]
    prob = row["fraud_probability"]
    decision = "🚩 FLAGGED as fraud" if prob >= THRESHOLD else "✅ Looks normal"

    col1, col2 = st.columns(2)
    col1.metric("Fraud probability", f"{prob:.2%}")
    col2.metric("Decision", decision)

    # --- SHAP explanation for this transaction ---
    st.subheader("Why did the model decide this?")

    X_row = df[feature_cols].iloc[[int(idx)]]
    shap_vals = explainer(X_row)

    # Plain-English summary: top features pushing the score
    contributions = pd.Series(shap_vals.values[0], index=feature_cols)
    top_up = contributions.sort_values(ascending=False).head(3)
    top_down = contributions.sort_values().head(3)

    st.markdown("**Top factors increasing fraud risk:**")
    for feat, val in top_up.items():
        st.write(f"- `{feat}` (pushed risk up by {val:+.2f})")

    st.markdown("**Top factors decreasing fraud risk:**")
    for feat, val in top_down.items():
        st.write(f"- `{feat}` (pushed risk down by {val:+.2f})")

    # Waterfall plot
    st.subheader("Visual breakdown")
    shap.plots.waterfall(shap_vals[0], max_display=12, show=False)
    fig = plt.gcf()
    st.pyplot(fig)
    plt.close(fig)