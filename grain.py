import numpy as np
import pandas as pd

#the model expects these seven measurements in the same order every time
FEATURES = [
    "Area", "Perimeter", "Compactness", "Kernel.Length",
    "Kernel.Width", "Asymmetry.Coeff", "Kernel.Groove"
]
NAMES = ["Kama", "Rosa", "Canadian"]


def measurements(data):
    #check the column names before putting them in the training order
    if not 1 <= len(data) <= 1000:
        raise ValueError("Enter between 1 and 1000 rows.")
    if sorted(data.columns) != sorted(FEATURES):
        raise ValueError("Use the seven column names from the example file.")

    #convert invalid entries to missing values so we can catch them together
    numbers = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    values = numbers.to_numpy(dtype="float32")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Every measurement must be a positive, finite number.")
    if (numbers["Compactness"] > 1).any():
        raise ValueError("Compactness cannot be greater than 1.")
    return values


def predict(model, data, limits):
    #the form sends one row and the uploaded file can send many
    values = measurements(data)
    if (values > 1000).any():
        raise ValueError("Check the units. Values above 1000 are unsupported.")

    #each row has three probabilities, the largest one gives the class
    probabilities = model(values, training=False).numpy()
    classes = probabilities.argmax(axis=1)
    result = data[FEATURES].copy()
    result["Prediction"] = [NAMES[number] for number in classes]
    result[NAMES] = probabilities

    #warn if even one measurement falls outside the range seen in training
    low, high = limits
    outside = (values < low) | (values > high)
    result["Outside training range"] = outside.any(axis=1)
    return result
