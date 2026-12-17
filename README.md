# COSC 31000 Final Project | Wheat Seed Classification

**Kapil Patel**  
Introduction to Artificial Neural Networks  
MLOps – End-to-End Machine Learning Lifecycle

[Deployed model](https://grainsight-ai.streamlit.app/) · [Jupyter notebook with outputs](GrainSight.ipynb) · [GitHub repository](https://github.com/kaps-is-it/IANN_Final_Project_Kapil_Patel)

For my final project, I chose [Wheat Seeds](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci) from the four datasets listed in the instructions. My goal was to predict whether a wheat kernel belongs to the Kama, Rosa or Canadian variety using seven measurements.

I chose this dataset because I wanted to be able to explain what happens to a single row of data from the time I load it in Python to the time the deployed model makes a prediction. One question I had to work through was how to make sure a measurement entered on the website gets processed exactly the same way as it did during training.

## How I prepared and visualized the data

The [CSV I used](seeds.csv) had 199 kernels, with 66 Kama, 68 Rosa and 65 Canadian. I checked for missing values and duplicate measurements and found neither. I used the seven measurement columns as inputs and kept `Type` as the answer the network had to learn.

The rows were sorted by variety. If I had taken the last 40 rows for testing, I would have tested the model entirely on Canadian wheat. I used a stratified split to keep all three varieties represented. I set aside 40 kernels for the final test and used the remaining 159 for training and validation.

In my [notebook](GrainSight.ipynb), I plotted the class counts, compared kernel area with width and made a correlation heatmap. The scatter plot helped me see why size alone could be misleading. Rosa kernels were generally larger, but some kernels from different varieties had very similar measurements.

## How I trained the network and tracked it in MLflow

I built the neural networks in [train.py](train.py) using TensorFlow and Keras. I started with two hidden layers of 16 and 8 neurons. I then doubled both layer sizes and tried the larger network again with 20% dropout. I also trained logistic regression to give me a simple baseline for comparison.

I used the same four validation folds for each model. I tracked the settings and scores in MLflow and saved the training and validation curves for each network. I compared the average macro F1 scores because this gives each variety equal weight.

| MLflow run | What I tested | Mean validation macro F1 |
| --- | --- | ---: |
| Logistic | Logistic regression baseline | 0.9681 |
| Small | 16 and 8 neurons | 0.9746 |
| Wide | 32 and 16 neurons | 0.9810 |
| Dropout | 32 and 16 neurons with 20% dropout | 0.9682 |

I selected **Wide**. Adding dropout lowered the average score in my experiment. The baseline also came quite close to the neural networks.

I used early stopping to keep the weights with the lowest validation loss in each fold. For Wide, the best epochs were 88, 120, 67 and 120. I took the median, 104, and trained a fresh network on all 159 development rows for that many epochs. I recorded this as a fifth MLflow run called `Final Wide`.

## What I found on the final test

My network correctly classified **34 of the 40 test kernels**, giving me **85% accuracy** and a **macro F1 of 0.848**.

The confusion matrix in my notebook helped me understand the six mistakes. Four were between Kama and Canadian and two were between Kama and Rosa. Every mistake involved Kama, so if I extended the project, I would start by looking more closely at the measurements of those kernels.

The 98.1% average validation accuracy and the 85% test accuracy answer different questions. I used the validation folds to choose the network and decide when to stop training. I kept the 40 test kernels out of both decisions. That's why I report 85% as my final accuracy. With a test set this small, even one prediction changes the result by 2.5 percentage points.

## How I deployed the model for the demo

I saved the normalization layer inside the [trained Keras model](results/grain.keras). This solved the issue of keeping the input measurements consistent. The app can accept the original values because the saved network already has the training means and variances.

I deployed [app.py](app.py) from GitHub to Streamlit Community Cloud. Both the single kernel form and the CSV upload use [grain.py](grain.py) to check the inputs, put the measurements in the correct order and select the variety with the highest probability.

**To test a new data point**, open the [deployed app](https://grainsight-ai.streamlit.app/), replace the sample measurements and press Enter. The prediction updates automatically. The three presets are training examples I included for the demo. For multiple kernels, the **Batch CSV** section accepts the same seven columns as [this example](results/examples.csv), without the `Type` column.

## Reproducing my submission

I included the executed notebook, Python files, [app dependencies](requirements.txt) and [training and testing dependencies](requirements-dev.txt) in this repository. The [fold scores](results/folds.csv) and [final results](results/summary.json) are available for review without rerunning training.

I used Python 3.11. From the project folder on macOS or Linux, I used the following setup.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

To run the app with the saved model, use `python -m streamlit run app.py`. To open the notebook, use `jupyter lab GrainSight.ipynb`. The command `python -m pytest -q` runs my [tests](test_project.py).

To repeat training and view the five runs in the local [MLflow dashboard](http://127.0.0.1:5050), run the commands below and select the GrainSight experiment. Training replaces the saved files in `results`.

```bash
python train.py
mlflow ui --backend-store-uri sqlite:///tracking.db --host 127.0.0.1 --port 5050
```

The original [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds) by Charytanowicz and colleagues is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It lists 210 kernels. My results are based on the 199 rows in the submitted CSV.
