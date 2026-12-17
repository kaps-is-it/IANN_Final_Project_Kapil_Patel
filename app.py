"""Run with streamlit run app.py."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from tensorflow import keras

from grain import FEATURES, NAMES, predict

st.set_page_config(page_title="GrainSight • Wheat classifier", page_icon="🌾", layout="wide")
OUT = Path(__file__).parent / "results"
info = json.loads((OUT / "summary.json").read_text())
samples = pd.read_csv(OUT / "examples.csv")
limits = info["limits"]


@st.cache_resource
def load_network(modified):
    return keras.models.load_model(OUT / "grain.keras", compile=False)


model = load_network((OUT / "grain.keras").stat().st_mtime)
st.markdown("""
<style>
.block-container{max-width:1140px;padding-top:3rem}
h1,h2,h3{font-family:Georgia,serif;letter-spacing:-.03em}
.banner{position:relative;overflow:hidden;background:#143e32;color:#fffaf0;
border-radius:20px;padding:26px 7% 26px 4%;margin-bottom:8px}
.banner b{font: bold 11px sans-serif;letter-spacing:3px;color:#f3ce79}
.banner h1{font-size:48px;color:#fffaf0;padding:6px 0}
.banner svg{position:absolute;right:4%;bottom:0;height:100%;width:25%}
@media(max-width:720px){.banner svg{display:none}.banner h1{font-size:36px}}
</style>""", unsafe_allow_html=True)
# Draw three wheat ears with paired kernels.
ear = '<path d="M0 0V158" stroke="#e6b967" stroke-width="2"/>'
for y in range(10, 92, 16):
    for side in (-1, 1):
        ear += f'<path transform="translate(0 {y}) scale({side} 1)" d="M2 11 Q3 -5 21 -12 Q20 5 2 11" fill="#ebc372"/>'
art = "".join(f'<g transform="translate({x} {y}) rotate({a})">{ear}</g>'
              for x, y, a in [(45, 56, -27), (126, 21, 0), (208, 58, 27)])
st.markdown(f"""<div class="banner"><b>WHEAT VARIETY CLASSIFIER</b>
<h1>GrainSight</h1>Seven measurements. Three wheat varieties.
<svg viewBox="0 0 250 170">{art}</svg></div>""", unsafe_allow_html=True)
single, batch, performance = st.tabs(["Single kernel", "Batch CSV", "Model results"])
with single:
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.subheader("Kernel measurements")
        sample = st.radio("Start with a training example", ["Sample A", "Sample B", "Sample C"],
                          horizontal=True)
        idx = ord(sample[-1]) - ord("A")
        if st.session_state.pop("reset_requested", False):
            for i in range(7):
                st.session_state.pop(f"{idx}-{i}", None)
        fields = ["Area", "Perimeter", "Compactness", "Kernel length", "Kernel width",
                  "Asymmetry coefficient", "Groove length"]
        cols = st.columns(2)
        values = []
        for i, label in enumerate(fields):
            value = cols[i % 2].number_input(label, value=float(samples.iloc[idx, i]),
                key=f"{idx}-{i}", format="%.4f", step=.0001 if i == 2 else .01,
                help=f"Training range {limits[0][i]:.4f} to {limits[1][i]:.4f}")
            values.append(value)
        if st.button("Reset example"):
            st.session_state["reset_requested"] = True
            st.rerun()
    with right:
        with st.container(border=True):
            st.caption("PREDICTED VARIETY")
            try:
                row = predict(model, pd.DataFrame([values], columns=FEATURES), limits).iloc[0]
                st.title(row["Prediction"])
                if row["Outside training range"]:
                    st.warning("At least one value lies outside the training range. Check your units.")
                for name in NAMES:
                    st.progress(float(row[name]), text=f"{name}  ·  {row[name]:.1%}")
                st.caption("Scores update as you edit. They show relative model probabilities, not guaranteed accuracy.")
            except ValueError as error:
                st.error(str(error))
        st.caption("Use measurements in the same units as the example CSV. This model always chooses among Kama, Rosa and Canadian.")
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
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{info['accuracy']:.1%}")
    b.metric("Macro F1", f"{info['macro_f1']:.3f}")
    c.metric("Test kernels", len(info["test_rows"]))
    st.write("Confusion matrix · Rows show the true variety. Columns show the prediction.")
    st.table(pd.DataFrame(info["matrix"], index=NAMES, columns=NAMES))
    st.subheader("Model selection")
    folds = pd.read_csv(OUT / "folds.csv")
    st.table(folds.groupby("candidate").agg(Accuracy=("accuracy","mean"),
             Macro_F1=("macro_f1","mean"), F1_SD=("macro_f1","std")).style.format("{:.3f}"))
    st.write(f"The {info['candidate']} network had the highest mean macro F1 among neural networks. We refit it for {info['epochs']} epochs on 159 kernels. Logistic regression serves as a benchmark.")
    st.caption("Four validation folds share data for early stopping and comparison. The separate 40-kernel test is small. Results may change for other harvests or measurement systems.")
