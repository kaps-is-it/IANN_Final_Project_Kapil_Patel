import hashlib
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from grain import FEATURES, NAMES, measurements

SEED = 42
OUT = Path("results")
FOLDS = 4
BATCH_SIZE = 16
MAX_EPOCHS = 120
PATIENCE = 12
LEARNING_RATE = 0.001

#each row gives the two hidden layer sizes and the dropout rate
CONFIGS = {
    "Small": (16, 8, 0.0),
    "Wide": (32, 16, 0.0),
    "Dropout": (32, 16, 0.2)
}


def load_data():
    data = pd.read_csv("seeds.csv")
    if data[FEATURES].duplicated().any():
        raise ValueError("Check for repeated kernels before splitting.")
    if not data["Type"].isin([1, 2, 3]).all():
        raise ValueError("Type must be 1, 2 or 3.")

    #the file uses 1 to 3 but the network outputs start at 0
    x = measurements(data[FEATURES])
    y = data["Type"].to_numpy(dtype=int) - 1

    #keep the row numbers so we can find each test kernel in the original file
    rows = np.arange(len(data))
    dev, test = train_test_split(rows, test_size=0.2, stratify=y, random_state=SEED)
    return x, y, dev, test


def build_model(training_data, name):
    first, second, dropout = CONFIGS[name]

    #learn the mean and variance from the training rows only
    scale = keras.layers.Normalization()
    scale.adapt(training_data)

    #saving the scaling layer here lets the app use the original measurements
    model = keras.Sequential([
        keras.Input(shape=(len(FEATURES),)),
        scale,
        keras.layers.Dense(first, activation="relu"),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(second, activation="relu"),
        keras.layers.Dense(len(NAMES), activation="softmax")
    ])

    #sparse cross entropy works with one integer label per kernel
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def scores(actual, predicted):
    #macro gives each variety the same weight
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro")
    }


def train_fold(name, fold, x_train, y_train, x_valid, y_valid):
    #use a simple linear model to see how much the neural networks add
    if name == "Logistic":
        baseline = make_pipeline(StandardScaler(), LogisticRegression())
        baseline.fit(x_train, y_train)
        return baseline.predict(x_valid), 0

    #start each fold with new weights
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED + fold)
    model = build_model(x_train, name)

    #go back to the weights with the lowest validation loss
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, restore_best_weights=True
    )
    training = model.fit(
        x_train, y_train,
        validation_data=(x_valid, y_valid),
        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[stop], verbose=0
    )

    #save the curves and count epochs from one instead of zero
    history = pd.DataFrame(training.history)
    path = OUT / f"{name}-{fold}.csv"
    history.to_csv(path, index=False)
    mlflow.log_artifact(str(path))
    best_epoch = int(history["val_loss"].idxmin()) + 1
    probabilities = model(x_valid, training=False).numpy()
    return probabilities.argmax(axis=1), best_epoch


def log_settings(name):
    mlflow.log_params({"candidate": name, "seed": SEED})
    if name in CONFIGS:
        first, second, dropout = CONFIGS[name]
        mlflow.log_params({
            "first": first, "second": second, "dropout": dropout,
            "batch": BATCH_SIZE, "lr": LEARNING_RATE
        })


def compare(x, y):
    #reuse the same four splits so each model sees the same validation rows
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(x, y))
    results = []

    for name in ["Logistic", "Small", "Wide", "Dropout"]:
        with mlflow.start_run(run_name=name):
            log_settings(name)
            mlflow.log_param("folds", FOLDS)
            if name in CONFIGS:
                mlflow.log_params({"patience": PATIENCE, "max_epochs": MAX_EPOCHS})

            #each row gets one turn in the validation set
            rows = []
            for fold, (train, valid) in enumerate(splits, start=1):
                predicted, epoch = train_fold(
                    name, fold, x[train], y[train], x[valid], y[valid]
                )
                metrics = scores(y[valid], predicted)
                mlflow.log_metrics(metrics, step=fold)
                rows.append({
                    "candidate": name, "fold": fold, "best_epoch": epoch,
                    "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]
                })

            #log the average and how much the scores changed between folds
            table = pd.DataFrame(rows)
            mlflow.log_metrics({
                "cv_accuracy": table["accuracy"].mean(),
                "cv_macro_f1": table["macro_f1"].mean(),
                "sd_f1": table["macro_f1"].std()
            })
            print(name, "mean macro F1", round(table["macro_f1"].mean(), 4))
            results.extend(rows)

    results = pd.DataFrame(results)
    results.to_csv(OUT / "folds.csv", index=False)
    return results


def choose_network(results):
    #logistic regression is only a reference for the required neural network
    networks = results[results["candidate"].isin(CONFIGS)]
    averages = networks.groupby("candidate", sort=False)["macro_f1"].mean()
    winner = averages.idxmax()

    #use the middle of the four best epoch counts to plan the final fit
    selected = networks[networks["candidate"] == winner]
    epochs = round(selected["best_epoch"].median())
    return winner, epochs


def save_results(name, epochs, x, y, dev, test, predicted):
    #keep the test scores and the training ranges with the saved network
    metrics = scores(y[test], predicted)
    mlflow.log_metric("test_accuracy", metrics["accuracy"])
    mlflow.log_metric("test_macro_f1", metrics["macro_f1"])
    report = classification_report(y[test], predicted, target_names=NAMES, output_dict=True)
    matrix = confusion_matrix(y[test], predicted)
    summary = {
        "candidate": name,
        "epochs": epochs,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "matrix": matrix.tolist(),
        "report": report,
        "limits": [x[dev].min(axis=0).tolist(), x[dev].max(axis=0).tolist()],
        "test_rows": test.tolist(),
        "sha256": hashlib.sha256(Path("seeds.csv").read_bytes()).hexdigest()
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    #pick one training example per variety for the app
    data = pd.read_csv("seeds.csv").iloc[dev]
    examples = data.drop_duplicates("Type").sort_values("Type")
    examples[FEATURES].to_csv(OUT / "examples.csv", index=False)
    mlflow.log_artifacts(str(OUT))
    print(name, epochs, metrics)
    print(matrix)


def main():
    OUT.mkdir(exist_ok=True)
    tf.config.experimental.enable_op_determinism()
    mlflow.set_tracking_uri("sqlite:///tracking.db")
    mlflow.set_experiment("GrainSight")

    #choose the model without looking at the test scores
    x, y, dev, test = load_data()
    results = compare(x[dev], y[dev])
    winner, epochs = choose_network(results)

    #train once more on all development rows and then check the test rows
    with mlflow.start_run(run_name="Final " + winner):
        log_settings(winner)
        mlflow.log_param("epochs", epochs)
        keras.utils.set_random_seed(SEED)
        model = build_model(x[dev], winner)
        model.fit(x[dev], y[dev], epochs=epochs, batch_size=BATCH_SIZE, verbose=0)
        model.save(OUT / "grain.keras")
        probabilities = model(x[test], training=False).numpy()
        predicted = probabilities.argmax(axis=1)
        save_results(winner, epochs, x, y, dev, test, predicted)


#only train when this file is run directly
if __name__ == "__main__":
    main()
