import json
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow import keras

from grain import FEATURES, NAMES, predict

st.set_page_config(page_title="Wheat Seed Classification")
RESULTS = Path(__file__).parent / "results"


#reuse the network until the saved file changes
@st.cache_resource
def load_model(path, modified_time):
    return keras.models.load_model(path, compile=False)


def enter_measurements(samples, limits):
    #start with a real training row so all seven boxes have example values
    options = ["Sample A", "Sample B", "Sample C"]
    choice = st.radio("Training example", options, horizontal=True)
    example = samples.iloc[options.index(choice)]
    reset = st.button("Reset example")

    labels = [
        "Area", "Perimeter", "Compactness", "Kernel length",
        "Kernel width", "Asymmetry coefficient", "Groove length"
    ]
    columns = st.columns(2)
    values = {}
    low, high = limits

    #give each box its own key so edits and resets affect the right sample
    for i, feature in enumerate(FEATURES):
        key = choice + feature
        if reset or key not in st.session_state:
            st.session_state[key] = float(example[feature])

        #compactness changes in smaller steps than the other measurements
        step = 0.0001 if feature == "Compactness" else 0.01
        column = columns[i % 2]
        values[feature] = column.number_input(
            labels[i], key=key, step=step, format="%.4f",
            help=f"Training range {low[i]:.4f} to {high[i]:.4f}"
        )
    return pd.DataFrame([values])


def show_prediction(model, data, limits):
    #the input form has one kernel so we only need the first result
    try:
        result = predict(model, data, limits)
    except ValueError as error:
        st.write(str(error))
        return

    row = result.iloc[0]
    st.write("**Predicted variety:**", row["Prediction"])
    if row["Outside training range"]:
        st.write("A measurement is outside the training range. Check the units.")

    #show the scores for all three varieties as percentages
    scores = []
    for name in NAMES:
        scores.append(f"{name}: {row[name]:.1%}")
    st.text("    ".join(scores))


def batch_predictions(model, samples, limits):
    st.write("Upload up to 1000 rows with the seven example columns. Leave out Type.")
    st.download_button("Download example CSV", samples.to_csv(index=False), "kernels.csv", "text/csv")
    upload = st.file_uploader("Measurements", type="csv")
    if upload is None:
        return

    #use the same checks and model for a whole file as for one kernel
    try:
        data = pd.read_csv(upload)
        result = predict(model, data, limits)
    except ValueError as error:
        st.write(str(error))
        return

    st.dataframe(result, hide_index=True)
    csv = result.to_csv(index=False)
    st.download_button("Download predictions", csv, "predictions.csv", "text/csv")


def show_results(info):
    #these numbers describe the separate test set
    st.write("Test results")
    st.write(f"Accuracy: {info['accuracy']:.1%}")
    st.write(f"Macro F1: {info['macro_f1']:.3f}")
    st.write(f"Test kernels: {len(info['test_rows'])}")
    st.write("Confusion matrix. Rows show the actual variety and columns show the prediction.")
    matrix = pd.DataFrame(info["matrix"], index=NAMES, columns=NAMES)
    st.table(matrix)

    #compare the validation scores separately from the final test scores
    st.write("Model selection")
    folds = pd.read_csv(RESULTS / "folds.csv")
    groups = folds.groupby("candidate")
    summary = groups[["accuracy", "macro_f1"]].mean()
    summary["F1 standard deviation"] = groups["macro_f1"].std()
    summary.columns = ["Accuracy", "Macro F1", "F1 standard deviation"]
    st.table(summary.round(3))
    st.write(f"{info['candidate']} had the highest average macro F1 among the networks.")
    st.write(f"Final training used {info['epochs']} epochs. Logistic regression was the baseline.")
    st.caption("The test set is small. Results may differ for other harvests.")


#load the saved files so the website never needs to train a model
path = RESULTS / "grain.keras"
model = load_model(path, path.stat().st_mtime)
info = json.loads((RESULTS / "summary.json").read_text())
samples = pd.read_csv(RESULTS / "examples.csv")
limits = info["limits"]

#keep the form black and white even when streamlit shows coloured controls
st.markdown("<style>.stApp {filter: grayscale(1)}</style>", unsafe_allow_html=True)
st.subheader("Wheat Seed Classification", anchor=False)
data = enter_measurements(samples, limits)
show_prediction(model, data, limits)

with st.expander("Batch CSV"):
    batch_predictions(model, samples, limits)

with st.expander("Model results"):
    show_results(info)
