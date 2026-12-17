# GrainSight

A COSC 31000 project that classifies individual wheat kernels from seven numerical measurements. The Streamlit app loads a trained TensorFlow/Keras network, supports CSV batches and displays validation and test results.

![GrainSight single kernel interface](docs/app.png)

## Run locally

From this directory use Python 3.11. On macOS or Linux with uv installed:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements-dev.txt
streamlit run app.py
```

Alternatively create the environment with `python3.11 -m venv .venv`, activate it and use `python -m pip install -r requirements-dev.txt`. For inference alone install only `requirements.txt`. A trained model is included. The app does not retrain during requests.

Open http://localhost:8501. Change a field and press Enter, or select a sample. The three presets are development examples, not test evidence. For batches use [the template](results/examples.csv) with 1–1,000 rows, positive numeric values, compactness at most one, no Type field and the original measurement units. The app flags observations beyond the development ranges. Scores are uncalibrated and always distributed across three known varieties.

## Reproduce the analysis

Run each command from the repository root in the activated development environment. The UI and Jupyter server each need their own terminal.

```bash
python train.py
python -m pytest -q
mlflow ui --backend-store-uri sqlite:///tracking.db --host 127.0.0.1 --port 5050
jupyter lab GrainSight.ipynb
```

Training replaces files in results and appends five MLflow runs. The notebook reads those files by default. Set RETRAIN to True only to repeat training. Restart the app after retraining. Each candidate logs hyperparameters and fold scores with the fold number as the MLflow step. Each neural run includes four CSV histories. The final run includes the network and evaluation artifacts. Open the GrainSight experiment at http://127.0.0.1:5050 and select the most recent five completed runs. Local tracking files stay out of Git because artifact paths are machine specific. [Fold results](results/folds.csv) and [test metrics](results/summary.json) travel with the repository. Fixed seeds and deterministic TensorFlow operations help reproducibility, though platform differences can affect the outcome.

## Data and method

The supplied seeds.csv has 199 unique rows, no missing cells and class counts 66, 68, 65. The [approved Kaggle dataset](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci) is based on [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds) by Charytanowicz et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reference has 210 rows. The reason for the difference is unknown. We kept the supplied file unchanged and used the conventional mapping 1 Kama, 2 Rosa and 3 Canadian. No image input is supported.

1. Validate the seven features and encode Type as 0–2. Reserve 40 stratified cases with seed 42.
2. Split the remaining 159 into four stratified folds. Each model fits its own scaling on training rows only.
3. Compare logistic regression and three two-hidden-layer ANNs. Adam uses a learning rate of 0.001, batches of 16 and at most 120 epochs. Restore the lowest validation loss after 12 epochs without improvement.
4. Select the ANN with the highest mean validation macro F1. Fit it on all development rows for the rounded median best epoch. Save normalization inside the model. Evaluate on the untouched test rows.

| Candidate | Hidden units | Mean accuracy | Mean macro F1 |
|---|---|---:|---:|
| Logistic regression | — | 96.88% | 0.9681 |
| Small | 16, 8 | 97.50% | 0.9746 |
| Wide | 32, 16 | 98.13% | 0.9810 |
| Dropout 20% | 32, 16 | 96.88% | 0.9682 |

Wide trained for 104 epochs. **Test accuracy was 85% (34/40), macro F1 0.848.** Four errors involved Kama and Canadian, two involved Kama and Rosa. Validation folds also guide stopping and selection, so validation results can be optimistic. Every test mistake changes accuracy by 2.5 percentage points. We cannot conclude that deep learning generally beats the linear model or that these results transfer to other harvests.

## File guide

- [Notebook](GrainSight.ipynb) contains executed analysis, source walkthrough, charts and errors.
- [Training](train.py) handles splitting, experiments, model selection and evaluation.
- [Shared inference](grain.py) validates inputs, orders features and labels probabilities.
- [App](app.py) provides the three tabs. [Tests](test_project.py) replay saved predictions and check invalid inputs.
- [Demo notes](docs/demo.md) explain the presentation and likely questions.

## Hosting later

For [Streamlit Community Cloud](https://streamlit.io/cloud), publish the project to GitHub, select main, app.py and Python 3.11. Community Cloud supports free public apps. Verify cold startup and memory usage with TensorFlow.

For [Google Cloud Run](https://cloud.google.com/run/pricing), the supplied Dockerfile reads PORT and runs Streamlit. Start with 2 GiB RAM, one CPU, zero minimum instances and one maximum instance for a class demo. Build on Linux amd64 with Cloud Build. Check billing, build and registry costs before creating resources. The container has not yet been built or cloud-tested. Never expose the local MLflow server. Add the live URL here after testing in a signed-out browser.
