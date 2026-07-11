"""
Train an ML model to solve the INVERSE antenna design problem:

    Input:  target frequency, dielectric constant, substrate height
    Output: patch Length (mm), patch Width (mm)

Traditionally an engineer calculates an initial guess with the formulas,
simulates it in HFSS/CST, sees the result is slightly off, and repeats.
This model learns to predict dimensions directly, and (in a full HFSS-backed
version) could replace most of those iterations.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

df = pd.read_csv("../data/antenna_dataset.csv")

X = df[["target_freq_ghz", "dielectric_constant", "substrate_height_mm"]]
y = df[["patch_length_mm", "patch_width_mm", "bandwidth_percent"]]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)

print("=== Model Performance (Test Set) ===")
for i, col in enumerate(y.columns):
    mae = mean_absolute_error(y_test.iloc[:, i], preds[:, i])
    r2 = r2_score(y_test.iloc[:, i], preds[:, i])
    print(f"{col:>20}: MAE = {mae:.4f}   R^2 = {r2:.4f}")

joblib.dump(model, "../data/antenna_model.pkl")
print("\nModel saved to ../data/antenna_model.pkl")

# Demo: instant prediction vs iterative calculation
print("\n=== Demo: Design a 2.4 GHz WiFi antenna on FR4 substrate ===")
target = pd.DataFrame([{
    "target_freq_ghz": 2.4,
    "dielectric_constant": 4.4,   # FR4
    "substrate_height_mm": 1.6    # common FR4 thickness
}])
pred = model.predict(target)[0]
print(f"Predicted Length: {pred[0]:.2f} mm")
print(f"Predicted Width:  {pred[1]:.2f} mm")
print(f"Predicted Bandwidth: {pred[2]:.2f} %")

# Compare against direct physics-equation calculation for the same target
import sys
sys.path.insert(0, ".")
from antenna_physics import patch_length, approx_bandwidth_percent

L, W, _ = patch_length(2.4e9, 4.4, 1.6e-3)
bw = approx_bandwidth_percent(1.6e-3, 4.4, W, L)
print(f"\nDirect physics-equation calculation (ground truth):")
print(f"Length: {L*1000:.2f} mm")
print(f"Width:  {W*1000:.2f} mm")
print(f"Bandwidth: {bw:.2f} %")
