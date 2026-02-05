from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("traffic_model.pkl")
le_target = joblib.load("target_encoder.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    input_data = pd.DataFrame([[ 
        data["latitude"],
        data["longitude"],
        data["hour"],
        data["day_type"],
        data["vehicle_count"],
        data["avg_speed"]
    ]],
    columns=["latitude","longitude","hour","day_type","vehicle_count","avg_speed"])

    prediction = model.predict(input_data)
    result = le_target.inverse_transform(prediction)

    return jsonify({"congestion_level": result[0]})

if __name__ == "__main__":
    app.run(debug=True)
