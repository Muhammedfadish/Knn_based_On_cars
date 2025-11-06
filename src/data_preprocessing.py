# ============================================================
# 🚗 CAR PRICE DATA PREPROCESSING & VISUALIZATION
# ============================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import os

# Create folders if not exist
os.makedirs('data', exist_ok=True)
os.makedirs('visuals', exist_ok=True)

# ------------------------------------------------------------
# STEP 1: Create Synthetic Dataset
# ------------------------------------------------------------
data = pd.DataFrame({
    'Age': np.random.randint(1, 10, 100),
    'Mileage': np.random.randint(5000, 100000, 100),
    'EngineSize': np.random.uniform(1.0, 4.5, 100),
    'Horsepower': np.random.randint(70, 300, 100),
    'Brand': np.random.choice(['Toyota', 'BMW', 'Ford', 'Audi', 'Hyundai'], 100),
    'PriceCategory': np.random.choice(['Low', 'Medium', 'High'], 100, p=[0.4, 0.4, 0.2])
})

print("✅ Dataset created successfully!")
print(data.head())

# ------------------------------------------------------------
# STEP 2: Encode Categorical Columns
# ------------------------------------------------------------
label_encoder = LabelEncoder()
data['Brand'] = label_encoder.fit_transform(data['Brand'])

# ------------------------------------------------------------
# STEP 3: Save Preprocessed Data
# ------------------------------------------------------------
data.to_csv('data/car_data.csv', index=False)
print("\n💾 Preprocessed dataset saved to 'data/car_data.csv'")

# ------------------------------------------------------------
# STEP 4: Visualization
# ------------------------------------------------------------
sns.countplot(x='PriceCategory', data=data, palette='coolwarm')
plt.title("Distribution of Car Price Categories")
plt.savefig('visuals/price_distribution.png')
plt.close()
print("📊 Visualization saved in 'visuals/' folder.")
