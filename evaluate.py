import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix
)

test_df = pd.read_csv("data/test.csv")

TARGET = "attack_class"

X_test = test_df.drop(
    columns=[
        c for c in [
            "attack_class",
            "label",
            "Label"
        ]
        if c in test_df.columns
    ]
)

y_test = test_df[TARGET]

X_test = X_test.replace(
    [np.inf, -np.inf],
    np.nan
)

X_test.fillna(0, inplace=True)

model = joblib.load(
    "models/intrusion_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

encoder = joblib.load(
    "models/label_encoder.pkl"
)

X_test = scaler.transform(X_test)

y_test = encoder.transform(y_test)

preds = model.predict(X_test)

print(
    "Accuracy:",
    accuracy_score(y_test, preds)
)

print(
    classification_report(
        y_test,
        preds,
        target_names=encoder.classes_
    )
)

print(
    confusion_matrix(
        y_test,
        preds
    )
)