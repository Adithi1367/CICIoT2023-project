# CICIoT2023 IoT Intrusion Detection System

A Machine Learning-based cybersecurity system that detects and classifies IoT network traffic into multiple attack categories using the CICIoT2023 dataset.

The system is trained on real network flow features and deployed as a Flask API for real-time predictions.

---

##  Dataset

### CICIoT2023 (Cybersecurity IoT Dataset)

- Source: CIC (Canadian Institute for Cybersecurity)
- Samples: ~134,000+ (test/validation subset used)
- Features: 39 network flow features
- Classes: 8 attack categories

### Attack Types:
- Benign  
- DDoS  
- DoS  
- Mirai  
- Recon  
- Spoofing  
- BruteForce  
- Web-based  

---

##  Objective

To build a machine learning system that can:

- Detect malicious IoT network traffic
- Classify attacks into multiple categories
- Support real-time prediction through an API

---

##  Machine Learning Pipeline

### Steps:
1. Data Loading (CSV format)
2. Data Cleaning (handling NaN & infinite values)
3. Feature Selection (39 network features)
4. Label Encoding (attack classes)
5. Feature Scaling (StandardScaler)
6. Model Training (XGBoost / Random Forest)
7. Model Evaluation:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - Confusion Matrix

---

## Model Performance

- **Accuracy:** ~85%
- Strong classes:
  - Mirai → F1 = 1.00
  - DDoS → F1 = 0.92
  - Spoofing → F1 = 0.90

- Weak classes:
  - BruteForce → Low recall
  - Web-based → Low precision/recall

---

##  Tech Stack

- Python 
- Pandas / NumPy
- Scikit-learn
- XGBoost
- Flask (API deployment)
- Joblib (model saving)

---

##  Project Structure

```text
ciciot2023_project/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── validation.csv
│
├── models/
│   ├── intrusion_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── train.py
├── evaluate.py
├── predict.py
├── anomaly_detection.py
├── app.py
├── requirements.txt
└── README.md
