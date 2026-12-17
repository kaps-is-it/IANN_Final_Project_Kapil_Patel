# Wheat Seed Classification

**Kapil Patel**  
COSC 31000 Introduction to Artificial Neural Networks  
Final Project

[Try my Streamlit app](https://grainsight-ai.streamlit.app/) · [Open my notebook](GrainSight.ipynb) · [View the GitHub repository](https://github.com/kaps-is-it/IANN_Final_Project_Kapil_Patel)

For my final project, I wanted to see how well a neural network could tell three varieties of wheat apart just from the size and shape of a kernel. The three varieties in my dataset are Kama, Rosa and Canadian.

I chose Wheat Seeds because I wanted to be able to follow one prediction all the way through the project. I can take a row from the CSV, see what happens to its seven measurements in the network and then enter those same numbers in the app to check the result. Having a small dataset also made it easier to try different versions of the network and compare them.

## How to try it

The easiest way to try the app is to switch between Sample A, B and C. I included these examples because most people probably don't know the perimeter or the asymmetry coefficient of a wheat kernel off the top of their head. You can also change any of the seven values and press Enter to see how the prediction changes.

For example, when I select Sample A, the app predicts Kama and gives it a score of about 99.7%. That percentage is for one kernel. The model's accuracy on the separate test set was **85%**. I explain how I got that number below.

To try several kernels at once, open **Batch CSV** and download the [example file](results/examples.csv). Keep the seven column names and leave out the Type column since that's what the model is trying to predict. You can upload up to 1,000 rows and download the predictions.

## How I prepared the data

I used the [Wheat Seeds dataset on Kaggle](https://www.kaggle.com/datasets/jmcaro/wheat-seedsuci). The original [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds) has 210 rows. The [CSV I worked with](seeds.csv) has 199. I checked for missing values and repeated measurements and didn't find any, so I kept all 199 rows.

Each row gives the area, perimeter, compactness, length, width, asymmetry coefficient and groove length of one kernel. The last column, Type, tells me which variety it is. I used 1 for Kama, 2 for Rosa and 3 for Canadian. In the training code I subtract one from each label because the three output positions in the network start at zero.

One detail that mattered here was the order of the rows. The CSV is sorted by variety. If I had just taken the last 40 rows for testing, every one of them would have been Canadian. I used a stratified split instead so that all three varieties were represented in both groups. I set aside 40 kernels for testing and used the other 159 for training and validation.

## How I compared the models

I started with logistic regression because I wanted to know how well a simpler model could do on the same measurements. Then I tried three neural networks in TensorFlow and Keras. First I increased the number of neurons in the two hidden layers. Then I kept those sizes the same and added dropout to see if it helped.

I used four-fold cross-validation so that each of the 159 kernels got a turn in the validation set. I used the same four groups for every model. For each round, I calculated the scaling values using only the training rows. I saved the normalization layer inside the neural network so the app can take measurements in their original units.

I compared the models using macro F1. It gives each variety equal weight when averaging the three F1 scores.

| Model | Hidden layers | Average validation macro F1 |
| --- | --- | ---: |
| Logistic regression | None | 0.9681 |
| Small | 16 and 8 neurons | 0.9746 |
| Wide | 32 and 16 neurons | 0.9810 |
| Dropout | 32 and 16 neurons with 20% dropout | 0.9682 |

The Wide network came out ahead. What stood out to me was how close logistic regression was to the neural networks. Adding dropout to the Wide network actually brought its average score down in this experiment.

I used Adam with a learning rate of 0.001 and a batch size of 16. I allowed up to 120 epochs and used early stopping if the validation loss didn't improve for 12 epochs.

The best epochs for Wide were 88, 120, 67 and 120. After sorting them, the two middle numbers were 88 and 120. Their average is 104. That's where the **104 epochs** in my final training run came from. I trained Wide again on all 159 development rows for that many epochs.

## How well did it work?

The model got **34 out of 40** test kernels right. That gave me 85% test accuracy and a macro F1 of 0.848.

I looked at the confusion matrix to see where the six mistakes happened. Four were mix-ups between Kama and Canadian, and the other two were between Kama and Rosa. Every mistake involved Kama in one direction or the other.

The average validation accuracy for Wide was 98.1%, so there was a fairly big drop on the test set. I used the validation scores to choose the network and decide when to stop training. The test rows were kept out of both decisions, which is why I report 85% as my final accuracy. With only 40 test kernels, even one more mistake changes that number by 2.5 percentage points.

If I continued this project, I'd try measurements from another harvest to see if the same varieties still get mixed up. The current model only knows three varieties, so even if someone enters measurements from a different variety, it will still pick one of those three.

## How the files work together

I put the graphs, training curves and the six incorrect predictions in [GrainSight.ipynb](GrainSight.ipynb). The outputs are saved, so you can read through it without training the model again.

- [train.py](train.py) splits the data, compares the models, records the runs in MLflow and saves the selected network.
- [grain.py](grain.py) checks the measurements, puts the columns in the right order and turns the three output scores into a variety name.
- [app.py](app.py) loads the [saved network](results/grain.keras) and uses the same prediction function for the form and the CSV upload.
- [test_project.py](test_project.py) checks the data split, the saved scores and whether a kernel gets the same prediction on its own and in a batch.

I deployed the app on Streamlit Community Cloud using Python 3.11. The app loads the saved model, so it doesn't have to train again when someone visits the page.

## How to run it locally

I used Python 3.11. On macOS or Linux, open a terminal in this folder and run the following commands.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open the local link Streamlit prints in the terminal. If you only want to run the app, you can install `requirements.txt` instead of `requirements-dev.txt`.

To open the notebook, stop Streamlit with Control C and run this command in the same terminal.

```bash
jupyter lab GrainSight.ipynb
```

To run the tests, use the following command with the same environment active.

```bash
python -m pytest -q
```

## How to repeat the training

I used MLflow to keep track of the settings and scores for each model. You can see the [fold scores](results/folds.csv) and [final test results](results/summary.json) without running MLflow.

To repeat the experiment, run the commands below. Training replaces the files in `results`, so make a copy first if you want to compare both runs. The notebook has a `retrain` option that runs the same code. You only need to do it once.

```bash
python train.py
mlflow ui --backend-store-uri sqlite:///tracking.db --host 127.0.0.1 --port 5050
```

Open [MLflow](http://127.0.0.1:5050) and select GrainSight. Each training session adds five runs. The first four are the models in the comparison table. Look at `cv_macro_f1` to compare them. The fifth run contains the final network and its test scores.

## Dataset credit

Charytanowicz and colleagues, [Seeds](https://archive.ics.uci.edu/dataset/236/seeds), UCI Machine Learning Repository. The original dataset is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
