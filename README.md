# CICIoT2023 - IoT Network Intrusion Detection System

A Machine Learning-based Intrusion Detection System (IDS) built using the CICIoT2023 dataset. Detects and classifies IoT network traffic into multiple attack categories using XGBoost.

---

## Dataset

The dataset is **not included** in this repo. Download from:
- https://www.unb.ca/cic/datasets/iotdataset-2023.html

After downloading, place files here:

```
data/
├── train.csv
├── test.csv
└── validation.csv
```

- 39 network flow features
- Classes: Benign, DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, Web-based attacks

---

## Project Structure

```
ciciot2023_project/
├── data/
├── models/
│   ├── intrusion_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
├── train.py
├── evaluate.py
├── predict.py
├── anomaly_detection.py
├── app.py
├── requirements.txt
└── README.md
```

---

## Setup & Usage

```bash
pip install -r requirements.txt
python train.py        # Train and save model
python evaluate.py     # Accuracy, F1, confusion matrix
python predict.py      # Run predictions
python app.py          # Start Flask API at http://127.0.0.1:5000
```

---

## Model Performance

| Class | F1-Score |
|-------|----------|
| Mirai | 1.00 |
| DDoS | 0.92 |
| Spoofing | 0.90 |
| BruteForce | Low (class imbalance) |

**Overall Accuracy: 85%**

---

## API Usage

`POST http://127.0.0.1:5000/predict`

```json
{
  "Header_Length": 54,
  "Protocol Type": 6,
  "Time_To_Live": 64,
  "Rate": 120,
  "syn_flag_number": 1,
  "ack_flag_number": 1,
  "TCP": 1,
  "HTTP": 1
}
```

Response:
```json
{ "prediction": "DDoS" }
```

---

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Flask, Joblib

---

## Known Issues

- Class imbalance affects BruteForce and Web-based attack detection
- Feature schema must match training data for predictions
