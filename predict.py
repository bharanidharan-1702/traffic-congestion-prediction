import joblib
import pandas as pd

# Load trained model
model = joblib.load("traffic_model.pkl")
le_target = joblib.load("target_encoder.pkl")

# Example input (CHANGE VALUES anytime)
latitude = 13.0075
longitude = 80.2560
hour = 18
day_type = 0     # 0 = weekday, 1 = weekend (based on your data)
vehicle_count = 150
avg_speed = 20

# Create dataframe (same column order as training)
input_data = pd.DataFrame([[latitude, longitude, hour, day_type, vehicle_count, avg_speed]],
columns=["latitude","longitude","hour","day_type","vehicle_count","avg_speed"])

# Predict
prediction = model.predict(input_data)

# Convert numeric result back to text
result = le_target.inverse_transform(prediction)

print("🚦 Predicted Traffic Congestion:", result[0])

