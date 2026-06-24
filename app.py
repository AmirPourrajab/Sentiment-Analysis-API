import joblib

from flask import Flask
from flask import request
from flask import jsonify


# -----------------------------
# 1. Create Flask app
# -----------------------------

app = Flask(__name__)


# -----------------------------
# 2. Load model
# -----------------------------

model = joblib.load("models/sentiment_model.pkl")


# -----------------------------
# 3. Home route
# -----------------------------

@app.route("/", methods=["GET"])
def home():
    return "Sentiment Analysis API is running"


# -----------------------------
# 4. Predict route
# -----------------------------

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if "text" not in data:
        return jsonify({
            "error": "Missing field: text"
        }), 400

    text = data["text"]

    prediction = model.predict([text])
    probability = model.predict_proba([text])

    positive_probability = probability[0][1]
    negative_probability = probability[0][0]

    if prediction[0] == 1:
        sentiment = "positive"
    else:
        sentiment = "negative"

    response = {
        "text": text,
        "prediction": int(prediction[0]),
        "sentiment": sentiment,
        "positive_probability": float(positive_probability),
        "negative_probability": float(negative_probability)
    }

    return jsonify(response)


# -----------------------------
# 5. Run app
# -----------------------------

if __name__ == "__main__":
    app.run(debug=True)