import pandas as pd
import joblib

model = joblib.load(
    "models/intrusion_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

encoder = joblib.load(
    "models/label_encoder.pkl"
)

sample = pd.read_csv(
    "sample.csv"
)

sample = scaler.transform(sample)

pred = model.predict(sample)

print(
    encoder.inverse_transform(pred)
)