import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix
from tensorflow import keras

from grain import FEATURES, NAMES, measurements, predict
from train import OUT, choose_network, load_data, scores

#load the same files that the website uses
info = json.loads((OUT / "summary.json").read_text())
model = keras.models.load_model(OUT / "grain.keras", compile=False)
samples = pd.read_csv(OUT / "examples.csv")
limits = info["limits"]


def test_split():
    #check that the data and the test row numbers have stayed the same
    x, y, dev, test = load_data()
    file_hash = hashlib.sha256(Path("seeds.csv").read_bytes()).hexdigest()
    assert file_hash == info["sha256"]
    assert set(dev).isdisjoint(test)
    assert test.tolist() == info["test_rows"]

    #the scaling layer should only know the development rows
    saved_mean = model.layers[0].mean.numpy()[0]
    np.testing.assert_allclose(saved_mean, x[dev].mean(axis=0), rtol=0.00001)


def test_model_choice():
    #repeat the selection using the saved fold scores
    folds = pd.read_csv(OUT / "folds.csv")
    name, epochs = choose_network(folds)
    assert name == info["candidate"]
    assert epochs == info["epochs"]


def test_saved_scores():
    #run the saved network on the same test rows and check all the counts
    x, y, dev, test = load_data()
    predicted = model(x[test]).numpy().argmax(axis=1)
    matrix = confusion_matrix(y[test], predicted)
    assert matrix.tolist() == info["matrix"]
    for key, value in scores(y[test], predicted).items():
        assert value == pytest.approx(info[key])


def test_predictions():
    #reversing the columns should not change which measurement is which
    reversed_columns = list(reversed(FEATURES))
    batch = predict(model, samples[reversed_columns], limits)
    assert batch["Prediction"].tolist() == NAMES
    np.testing.assert_allclose(batch[NAMES].sum(axis=1), 1, atol=0.000001)

    #the form and the file upload should give the same probabilities
    for i in range(len(samples)):
        single = predict(model, samples.iloc[[i]], limits)
        np.testing.assert_allclose(single[NAMES], batch.iloc[[i]][NAMES], atol=0.000001)


#try one input mistake at a time
@pytest.mark.parametrize("bad_data", [
    samples.head(0),
    samples.drop(columns="Area"),
    samples.assign(Area=-1),
    samples.assign(Area=np.inf),
    samples.assign(Area="bad"),
    samples.assign(Area=np.nan),
    samples.assign(Compactness=1.5),
    samples.assign(Type=3)
])
def test_invalid_data(bad_data):
    with pytest.raises(ValueError):
        measurements(bad_data)


def test_unusual_input():
    #a large but valid value should give a warning
    result = predict(model, samples.assign(Area=30), limits)
    assert result["Outside training range"].all()
