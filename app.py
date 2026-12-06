"""Pneumonia screening demo: upload a chest X-ray, get the predicted class and probability."""
import json
import os

import streamlit as st
import torch

import model_def as md

HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Chest X-ray Pneumonia Screening", page_icon="🫁", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    meta = json.load(open(os.path.join(HERE, "model_meta.json")))
    model = md.build_full(meta["arch"], meta["head_kind"], meta["dropout"], pretrained=False)
    model.load_state_dict(torch.load(os.path.join(HERE, "best_model.pt"), map_location="cpu"))
    model.eval()
    return model, meta


model, meta = load_model()

st.title("Chest X-ray Pneumonia Screening")
st.caption(f"Model: {meta['name']} (input {meta['img_size']}x{meta['img_size']} grayscale). "
           "Trained on the RSNA Pneumonia Detection Challenge subset. Educational demo only, not a medical device.")

thr_default = float(meta["threshold_default"])
thr_screen = float(meta["threshold_screening"])
mode = st.radio("Decision threshold",
                [f"Screening ({thr_screen:.2f}, favours catching cases)", f"Default ({thr_default:.2f})"], index=0)
thr = thr_screen if mode.startswith("Screening") else thr_default

up = st.file_uploader("Upload a chest X-ray (DICOM, PNG or JPG)", type=["dcm", "png", "jpg", "jpeg"])
if up is not None:
    try:
        img = md.load_gray(up.getvalue())
    except Exception as e:  # unreadable file
        st.error(f"Could not read this file: {e}")
        st.stop()
    p = md.predict_prob(model, img)
    left, right = st.columns(2)
    with left:
        st.image(img, caption="Image as seen by the model (128x128)", clamp=True, width=300)
    with right:
        label = "Pneumonia suspected" if p >= thr else "No pneumonia flagged"
        (st.error if p >= thr else st.success)(label)
        st.metric("Probability of pneumonia", f"{p * 100:.1f}%")
        st.progress(min(max(p, 0.0), 1.0))
        st.caption(f"Predicted class: **{meta['classes'][int(p >= thr)]}** at threshold {thr:.2f}")
    st.info("This tool is a screening aid and can be wrong, particularly on look-alike chest conditions. "
            "A clinician must review every image.")
else:
    st.write("Upload an image to see the prediction.")
