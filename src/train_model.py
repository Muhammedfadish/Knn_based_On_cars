# ============================================================
# 🤖 KNN MODEL TRAINING - CAR PRICE CATEGORY PREDICTION
# ============================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

# Create folders
os.makedirs('models', exist_ok=True)
os.makedirs('visuals', exist_ok=True)

# ------------------------------------------------------------
# STEP 1: Load Data
# ------------------------------------------------------------
data = pd.read_csv('data/car_data.csv')
print("✅ Data loaded successfully!")

# ------------------------------------------------------------
# STEP 2: Split Features and Target
# ------------------------------------------------------------
X = data.drop('PriceCategory', axis=1)
y = data['PriceCategory']

# ------------------------------------------------------------
# STEP 3: Scale Data
# ------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------------------
# STEP 4: Split into Train/Test
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------
# STEP 5: Train KNN Model
# ------------------------------------------------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
print("\n🤖 Model trained successfully!")

# ------------------------------------------------------------
# STEP 6: Evaluate Model
# ------------------------------------------------------------
y_pred = knn.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Model Accuracy: {acc*100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=['Low', 'Medium', 'High'])
sns.heatmap(cm, annot=True, cmap='Blues', fmt='d',
            xticklabels=['Low', 'Medium', 'High'],
            yticklabels=['Low', 'Medium', 'High'])
plt.title("Confusion Matrix - Car Price Category Prediction")
plt.savefig('visuals/confusion_matrix.png')
plt.close()

print("\n🧾 Classification Report:")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# STEP 7: Save Model and Scaler
# ------------------------------------------------------------
joblib.dump(knn, 'models/knn_car_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("\n💾 Model and Scaler saved in 'models/' folder!")
