from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

model = joblib.load("models/intrusion_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoder = joblib.load("models/label_encoder.pkl")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    df = pd.read_csv(filepath)

    X = scaler.transform(df)

    predictions = model.predict(X)

    labels = encoder.inverse_transform(predictions)

    results = pd.DataFrame({
        "Prediction": labels
    })

    table = results.head(50).to_html(
        classes="table table-striped",
        index=False
    )

    return render_template(
        "index.html",
        table=table
    )

if __name__ == "__main__":
    app.run(debug=True)