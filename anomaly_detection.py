import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

train_df = pd.read_csv(
    "data/train.csv"
)

X = train_df.drop(
    columns=[
        c for c in [
            "attack_class",
            "label",
            "Label"
        ]
        if c in train_df.columns
    ]
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X.fillna(0, inplace=True)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

model = IsolationForest(
    contamination=0.05,
    random_state=42
)

model.fit(X_scaled)

joblib.dump(
    model,
    "models/anomaly_detector.pkl"
)

print("Anomaly Detector Saved")