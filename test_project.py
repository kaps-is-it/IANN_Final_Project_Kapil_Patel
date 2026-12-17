import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix
from tensorflow import keras

from grain import FEATURES, NAMES, measurements, predict
from train import load_data, OUT, scores

info = json.loads((OUT / "summary.json").read_text())
model = keras.models.load_model(OUT / "grain.keras", compile=False)
sample = pd.read_csv(OUT / "examples.csv")


def test_replay():
    x, y, dev, test = load_data()
    assert hashlib.sha256(open("seeds.csv", "rb").read()).hexdigest() == info["sha256"]
    assert not set(dev) & set(test)
    assert test.tolist() == info["test_rows"]
    np.testing.assert_allclose(model.layers[0].mean.numpy()[0], x[dev].mean(axis=0), rtol=1e-5)
    pred = model(x[test]).numpy().argmax(1)
    assert confusion_matrix(y[test], pred).tolist() == info["matrix"]
    for key, value in scores(y[test], pred).items():
        assert value == pytest.approx(info[key])


def test_single_batch_and_order():
    batch = predict(model, sample[FEATURES[::-1]], info["limits"])
    assert batch.Prediction.tolist() == NAMES
    np.testing.assert_allclose(batch[NAMES].sum(axis=1), 1, atol=1e-6)
    for i in range(3):
        single = predict(model, sample.iloc[[i]], info["limits"])
        np.testing.assert_allclose(single[NAMES], batch.iloc[[i]][NAMES], atol=1e-6)


@pytest.mark.parametrize("bad", [sample.iloc[:0], sample.drop(columns="Area"),
    sample.assign(Area=-1), sample.assign(Area=np.inf), sample.assign(Area="bad"),
    sample.assign(Area=np.nan), sample.assign(Compactness=1.5), sample.assign(Type=3)])
def test_invalid(bad):
    with pytest.raises(ValueError):
        measurements(bad)


def test_unusual_input():
    assert predict(model, sample.assign(Area=30), info["limits"])["Outside training range"].all()
