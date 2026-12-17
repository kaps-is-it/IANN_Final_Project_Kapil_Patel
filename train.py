"""Run from the project directory with python train.py."""
import hashlib
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from grain import FEATURES, NAMES, measurements

keras = tf.keras
SEED = 42
OUT = Path("results")
CONFIGS = {"Small": (16, 8, 0.0), "Wide": (32, 16, 0.0), "Dropout": (32, 16, 0.2)}


def load_data():
    df = pd.read_csv("seeds.csv")
    if df[FEATURES].duplicated().any() or not df.Type.isin([1, 2, 3]).all():
        raise ValueError("Check duplicate kernels or unknown classes.")
    x = measurements(df.drop(columns="Type"))
    y = df.Type.to_numpy(dtype=int) - 1
    dev, test = train_test_split(np.arange(len(y)), stratify=y, test_size=.2, random_state=SEED)
    return x, y, dev, test


def build_model(training_data, first, second, dropout):
    # Saving this layer with the network keeps the website's scaling identical.
    scale = keras.layers.Normalization()
    scale.adapt(training_data)
    model = keras.Sequential([
        keras.Input(shape=(7,)), scale,
        keras.layers.Dense(first, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(second, activation="relu"),
        keras.layers.Dense(3, activation="softmax")
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def scores(y, predicted):
    return dict(accuracy=accuracy_score(y, predicted),
                macro_f1=f1_score(y, predicted, average="macro"))


def compare(x, y):
    rows = []
    folds = StratifiedKFold(4, shuffle=True, random_state=SEED)
    for name in ["Logistic", *CONFIGS]:
        with mlflow.start_run(run_name=name):
            mlflow.log_params(dict(seed=SEED, folds=4, candidate=name))
            if name in CONFIGS:
                mlflow.log_params(dict(zip(["first", "second", "dropout"], CONFIGS[name])))
                mlflow.log_params(dict(batch=16, patience=12, max_epochs=120, lr=.001))
            for fold, (tr, val) in enumerate(folds.split(x, y), 1):
                epoch = 0
                if name == "Logistic":
                    baseline = make_pipeline(StandardScaler(), LogisticRegression())
                    baseline.fit(x[tr], y[tr])
                    pred = baseline.predict(x[val])
                else:
                    keras.backend.clear_session()
                    keras.utils.set_random_seed(SEED + fold)
                    model = build_model(x[tr], *CONFIGS[name])
                    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                                         restore_best_weights=True)
                    history = model.fit(x[tr], y[tr], validation_data=(x[val], y[val]),
                                        epochs=120, batch_size=16, callbacks=[stop], verbose=0)
                    epoch = int(np.argmin(history.history["val_loss"])) + 1
                    path = OUT / f"{name}-{fold}.csv"
                    pd.DataFrame(history.history).to_csv(path, index=False)
                    mlflow.log_artifact(str(path))
                    pred = model(x[val], training=False).numpy().argmax(axis=1)
                metrics = scores(y[val], pred)
                rows.append(dict(candidate=name, fold=fold, best_epoch=epoch, **metrics))
                mlflow.log_metrics(metrics, step=fold)
                print(rows[-1], flush=True)
            current = pd.DataFrame(rows[-4:])
            mlflow.log_metrics(dict(cv_accuracy=current.accuracy.mean(),
                                    cv_macro_f1=current.macro_f1.mean(),
                                    sd_f1=current.macro_f1.std()))
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "folds.csv", index=False)
    means = runs.groupby("candidate").macro_f1.mean()
    winner = means[list(CONFIGS)].idxmax()
    epochs = round(runs[runs.candidate == winner].best_epoch.median())
    return winner, epochs


def main():
    OUT.mkdir(exist_ok=True)
    tf.config.experimental.enable_op_determinism()
    mlflow.set_tracking_uri("sqlite:///tracking.db")
    mlflow.set_experiment("GrainSight")
    x, y, dev, test = load_data()
    winner, epochs = compare(x[dev], y[dev])
    with mlflow.start_run(run_name="Final " + winner):
        keras.utils.set_random_seed(SEED)
        model = build_model(x[dev], *CONFIGS[winner])
        mlflow.log_params(dict(candidate=winner, epochs=epochs, seed=SEED, batch=16))
        model.fit(x[dev], y[dev], epochs=epochs, batch_size=16, verbose=0)
        model.save(OUT / "grain.keras")
        pred = model(x[test], training=False).numpy().argmax(axis=1)
        metrics = scores(y[test], pred)
        mlflow.log_metrics({"test_" + k: v for k, v in metrics.items()})
        info = dict(candidate=winner, epochs=epochs, **metrics,
                    matrix=confusion_matrix(y[test], pred).tolist(),
                    report=classification_report(y[test], pred, target_names=NAMES, output_dict=True),
                    limits=[x[dev].min(0).tolist(), x[dev].max(0).tolist()],
                    test_rows=test.tolist(), sha256=hashlib.sha256(Path("seeds.csv").read_bytes()).hexdigest())
        (OUT / "summary.json").write_text(json.dumps(info, indent=2))
        examples = [dev[y[dev] == i][0] for i in range(3)]
        pd.read_csv("seeds.csv").loc[examples, FEATURES].to_csv(OUT / "examples.csv", index=False)
        mlflow.log_artifacts(str(OUT))
        print(winner, epochs, metrics, info["matrix"])


if __name__ == "__main__":
    main()
