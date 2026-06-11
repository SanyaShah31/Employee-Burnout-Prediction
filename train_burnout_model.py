import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import os

# ==============================
# 1. LOAD DATASETS
# ==============================

df1 = pd.read_csv("corporate_work_hours_productivity.csv")
df2 = pd.read_csv("synthetic_employee_burnout.csv")

print("Dataset1 shape:", df1.shape)
print("Dataset2 shape:", df2.shape)

# ==============================
# 2. FIX TARGET COLUMN NAME
# ==============================

for df in [df1, df2]:
    for col in df.columns:
        if "burn" in col.lower():
            df.rename(columns={col: "Burnout"}, inplace=True)

# ==============================
# 3. COMBINE DATASETS
# ==============================

df = pd.concat([df1, df2], ignore_index=True)
print("Combined shape:", df.shape)

# ==============================
# 4. REMOVE TARGET NaN
# ==============================

df = df.dropna(subset=["Burnout"])

# ==============================
# 5. HANDLE MISSING VALUES
# ==============================

for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].mean())

for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = df[col].fillna("Unknown")

# ==============================
# 6. ENCODE CATEGORICAL
# ==============================

label_encoders = {}

for col in df.select_dtypes(include=['object', 'string']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ==============================
# 7. SPLIT FEATURES & TARGET
# ==============================

X = df.drop("Burnout", axis=1)
y = df["Burnout"]

# 🔥 SAVE FEATURE NAMES (VERY IMPORTANT)
feature_names = X.columns.tolist()

# ==============================
# 8. NORMALIZATION (KEEP DATAFRAME)
# ==============================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================
# 9. TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ==============================
# 10. TRAIN MODEL
# ==============================

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# ==============================
# 11. EVALUATION
# ==============================

accuracy = model.score(X_test, y_test)
print(f"✅ Model Accuracy: {accuracy:.2f}")

# ==============================
# 12. SAVE EVERYTHING
# ==============================

os.makedirs("models", exist_ok=True)

with open("models/burnout_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# 🔥 SAVE FEATURE NAMES (CRITICAL)
with open("models/feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

print("✅ Model + Scaler + Feature names saved!")