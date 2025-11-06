# ============================================================
# 🧠 TEST TRAINED KNN MODEL - CAR PRICE PREDICTION
# ============================================================

import numpy as np
import joblib

# ------------------------------------------------------------
# STEP 1: Load Model and Scaler
# ------------------------------------------------------------
model = joblib.load('models/knn_car_model.pkl')
scaler = joblib.load('models/scaler.pkl')

print("✅ Model and Scaler loaded successfully!")

# ------------------------------------------------------------
# STEP 2: Take Input from User
# ------------------------------------------------------------
print("\nEnter car details below:")
age = int(input("Car Age (in years): "))
mileage = int(input("Mileage (in km): "))
engine = float(input("Engine Size (in liters): "))
hp = int(input("Horsepower: "))
brand_code = int(input("Brand Code (Toyota=4, BMW=0, Ford=2, Audi=1, Hyundai=3): "))

# ------------------------------------------------------------
# STEP 3: Prepare Data and Predict
# ------------------------------------------------------------
new_car = np.array([[age, mileage, engine, hp, brand_code]])
new_car_scaled = scaler.transform(new_car)
prediction = model.predict(new_car_scaled)[0]

print(f"\n🚘 The predicted price category for this car is: **{prediction}**")
