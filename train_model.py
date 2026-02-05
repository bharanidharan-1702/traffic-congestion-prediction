import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load Excel data
data = pd.read_excel("adyar_traffic_dataset_500.xlsx")

# Encode target
le_target = LabelEncoder()
data["congestion_level"] = le_target.fit_transform(data["congestion_level"])

# Features and target
X = data.drop("congestion_level", axis=1)
y = data["congestion_level"]

# Split data (training + testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# --- TESTING ---
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("✅ Model Accuracy:", accuracy * 100, "%")

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# Save model
joblib.dump(model, "traffic_model.pkl")
joblib.dump(le_target, "target_encoder.pkl")

print("\n✅ Model trained, tested, and saved successfully!")
