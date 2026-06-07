import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from xgboost import XGBClassifier


# LOAD DATA

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")


# TARGET

TARGET = "attack_class"

# FEATURES

drop_cols = [
    "attack_class",
    "label",
    "Label"
]

X_train = train_df.drop(
    columns=[c for c in drop_cols if c in train_df.columns]
)

X_val = val_df.drop(
    columns=[c for c in drop_cols if c in val_df.columns]
)

y_train = train_df[TARGET]
y_val = val_df[TARGET]

# HANDLE MISSING VALUES

X_train = X_train.replace(
    [np.inf, -np.inf],
    np.nan
)

X_val = X_val.replace(
    [np.inf, -np.inf],
    np.nan
)

X_train.fillna(0, inplace=True)
X_val.fillna(0, inplace=True)

# ENCODE TARGET

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train)
y_val = label_encoder.transform(y_val)

# SCALE FEATURES

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# MODEL

model = XGBClassifier(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42
)

model.fit(X_train, y_train)


# VALIDATION


preds = model.predict(X_val)

print(
    classification_report(
        y_val,
        preds,
        target_names=label_encoder.classes_
    )
)


# SAVE


joblib.dump(
    model,
    "models/intrusion_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    label_encoder,
    "models/label_encoder.pkl"
)

print("Training Complete")