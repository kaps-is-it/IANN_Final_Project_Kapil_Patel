"""Run with streamlit run app.py."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow import keras

from grain import FEATURES, NAMES, predict

st.set_page_config(page_title="Wheat Seed Classification")
OUT = Path(__file__).parent / "results"
info = json.loads((OUT / "summary.json").read_text())
samples = pd.read_csv(OUT / "examples.csv")
limits = info["limits"]


@st.cache_resource
def load_network(modified):
    return keras.models.load_model(OUT / "grain.keras", compile=False)


model = load_network((OUT / "grain.keras").stat().st_mtime)
st.title("Wheat Seed Classification")
st.write("COSC 31000 – Final Project")

single, batch, performance = st.tabs(["Single kernel", "Batch CSV", "Model results"])
with single:
    st.write("Choose a sample or enter your own measurements. The prediction updates automatically.")
    options = ["Sample A", "Sample B", "Sample C"]
    sample = st.radio("Training example", options, horizontal=True)
    idx = options.index(sample)

    fields = ["Area", "Perimeter", "Compactness", "Kernel length", "Kernel width",
              "Asymmetry coefficient", "Groove length"]
    if st.button("Reset example"):
        for i in range(len(fields)):
            st.session_state[f"{idx}-{i}"] = float(samples.iloc[idx, i])

    cols = st.columns(2)
    values = []
    for i, label in enumerate(fields):
        key = f"{idx}-{i}"
        if key not in st.session_state:
            st.session_state[key] = float(samples.iloc[idx, i])
        value = cols[i % 2].number_input(
            label, key=key, format="%.4f", step=.0001 if i == 2 else .01,
            help=f"Training range {limits[0][i]:.4f} to {limits[1][i]:.4f}")
        values.append(value)

    try:
        row = predict(model, pd.DataFrame([values], columns=FEATURES), limits).iloc[0]
        st.write("**Predicted variety:**", row["Prediction"])
        if row["Outside training range"]:
            st.warning("At least one value lies outside the training range. Check your units.")
        st.text("    ".join(f"{name}: {row[name]:.1%}" for name in NAMES))
        st.caption("These are model probabilities for this kernel. See Model results for test accuracy.")
    except ValueError as error:
        st.error(str(error))

with batch:
    st.subheader("Classify a batch")
    st.write("Upload up to 1,000 kernels using the seven headers in the template. Omit the Type column.")
    st.download_button("Download example CSV", samples.to_csv(index=False), "kernels.csv", "text/csv")
    upload = st.file_uploader("Measurements", type="csv")
    if upload:
        try:
            result = predict(model, pd.read_csv(upload), limits)
            st.dataframe(result, hide_index=True)
            st.download_button("Download predictions", result.to_csv(index=False), "predictions.csv", "text/csv")
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
with performance:
    st.subheader("Held-out test results")
    st.write(f"Accuracy: {info['accuracy']:.1%}")
    st.write(f"Macro F1: {info['macro_f1']:.3f}")
    st.write(f"Test kernels: {len(info['test_rows'])}")
    st.write("Confusion matrix · Rows show the true variety. Columns show the prediction.")
    st.table(pd.DataFrame(info["matrix"], index=NAMES, columns=NAMES))
    st.subheader("Model selection")
    folds = pd.read_csv(OUT / "folds.csv")
    st.table(folds.groupby("candidate").agg(Accuracy=("accuracy","mean"),
             Macro_F1=("macro_f1","mean"), F1_SD=("macro_f1","std")).style.format("{:.3f}"))
    st.write(f"The {info['candidate']} network had the highest mean macro F1 among neural networks. We refit it for {info['epochs']} epochs on 159 kernels. Logistic regression serves as a benchmark.")
    st.caption("Four validation folds share data for early stopping and comparison. The separate 40-kernel test is small. Results may change for other harvests or measurement systems.")
