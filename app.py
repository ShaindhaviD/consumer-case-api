from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# load models
model = joblib.load("best_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")

@app.route("/")
def home():
    return "Consumer Case API Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    title = data["title"]
    description = data["description"]

    text = title + " " + description

    vector = vectorizer.transform([text])

    probs = model.predict_proba(vector)[0]

    top3_idx = probs.argsort()[-3:][::-1]

    results = []

    for i in top3_idx:
        label = label_encoder.inverse_transform([i])[0]
        score = float(probs[i])

        results.append({
            "label": label,
            "score": round(score,3)
        })

    return jsonify({
        "top3": results
    })
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)