import os
import json
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
from typing import List
from ig_api import hide_comment, delete_comment, list_media_comments

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="Fake Message Detector (Instagram)", page_icon="🛡️", layout="wide")

st.title("🛡️ Fake Message Detector for Instagram (Streamlit)")
st.caption("Baseline TF-IDF + Logistic Regression • Replace with your dataset for best results.")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "model.pkl")
    vectorizer = joblib.load(MODELS / "vectorizer.pkl")
    metrics_path = OUTPUTS / "metrics.json"
    metrics = None
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return model, vectorizer, metrics

try:
    model, vectorizer, metrics = load_artifacts()
except Exception as e:
    st.error("Models not found. Please run `python src/train.py` first to create model.pkl and vectorizer.pkl.")
    st.stop()

with st.expander("Model metrics", expanded=False):
    st.json(metrics or {"info": "metrics.json not found"})

col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("Single message check")
    threshold = st.slider("Fake threshold (probability ≥ threshold → label 'fake')", 0.05, 0.95, 0.50, 0.01)
    msg = st.text_area("Paste a message", height=140, placeholder="Example: Win a FREE iPhone! Click the link now...")
    if st.button("Predict"):
        if msg.strip():
            proba = float(model.predict_proba(vectorizer.transform([msg]))[:, 1][0])
            label = "fake" if proba >= threshold else "real"
            st.markdown(f"**Prediction:** `{label}`  •  **P(fake):** `{proba:.3f}`  •  **Threshold:** `{threshold:.2f}`")
        else:
            st.warning("Please paste a message.")

with col2:
    st.subheader("Bulk check (CSV)")
    uploaded = st.file_uploader("Upload CSV with a `text` column", type=["csv"])
    auto_label = st.checkbox("Add prediction columns to CSV preview", value=True)
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must have a 'text' column.")
        else:
            probs = model.predict_proba(vectorizer.transform(df["text"].astype(str)))[:, 1]
            if auto_label:
                df["p_fake"] = probs
                df["pred_label"] = (df["p_fake"] >= threshold).astype(int).map({1: "fake", 0: "real"})
            st.dataframe(df.head(50))
            st.download_button("Download results CSV", df.to_csv(index=False).encode("utf-8"), file_name="predictions.csv", mime="text/csv")

st.markdown("---")
st.header("Instagram Moderation (Comments) — optional")
st.caption("Provide your long‑lived Page access token with `instagram_manage_comments` permission.")

token = st.text_input("Access Token (not stored)", type="password", value=os.getenv("IG_ACCESS_TOKEN", ""))
tab1, tab2, tab3 = st.tabs(["Hide/Delete by Comment ID", "List Comments by Media ID", "Auto‑moderate by text"])

with tab1:
    comment_id = st.text_input("Comment ID")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Hide comment"):
            if not (token and comment_id):
                st.warning("Token and comment ID are required.")
            else:
                res = hide_comment(comment_id, token)
                st.code(res)
    with c2:
        if st.button("Delete comment"):
            if not (token and comment_id):
                st.warning("Token and comment ID are required.")
            else:
                res = delete_comment(comment_id, token)
                st.code(res)

with tab2:
    media_id = st.text_input("Media ID (to fetch comments)")
    limit = st.number_input("Limit", min_value=1, max_value=200, value=25, step=1)
    if st.button("Fetch comments"):
        if not (token and media_id):
            st.warning("Token and media ID are required.")
        else:
            res = list_media_comments(media_id, token, limit=int(limit))
            if res["ok"] and res.get("json"):
                items = res["json"].get("data", [])
                st.write(f"Fetched {len(items)} comments:")
                st.json(items)
            else:
                st.code(res)

with tab3:
    st.write("Paste a comment text to score it and then choose an action.")
    c_text = st.text_area("Comment text", height=100)
    action = st.selectbox("Action if classified as 'fake'", ["Do nothing", "Hide (recommended)", "Delete"])
    if st.button("Score & (optionally) act"):
        if not c_text.strip():
            st.warning("Please paste comment text.")
        else:
            prob = float(model.predict_proba(vectorizer.transform([c_text]))[:, 1][0])
            predicted_fake = prob >= threshold
            st.write(f"P(fake) = {prob:.3f} • Threshold = {threshold:.2f} • Predicted Fake? {'Yes' if predicted_fake else 'No'}")
            if predicted_fake and action != "Do nothing":
                st.info("To perform the action you must go to the 'Hide/Delete by Comment ID' tab and submit the actual comment ID.")
                st.caption("This tab only helps score text. The API requires the comment's numeric ID to act.")