
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)



# 🔹 Load ML model with joblib
model = joblib.load("random_forest_hydroponic_SYN5k-_V1.pkl")



# 🔹 API: Predict lettuce health
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        ph = float(data["ph"])
        ec = float(data["ec"])
        temp = float(data["temperature"])

        # Format features as 2D array
        features = np.array([[ph, ec, temp]])
        prediction = model.predict(features)[0]  # 0 = Unhealthy, 1 = Healthy

        # Convert numeric to label
        label = "Healthy" if prediction == 1 else "Unhealthy"

        return jsonify({"status": "success", "prediction": label})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
