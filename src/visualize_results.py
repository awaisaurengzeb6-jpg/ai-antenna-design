import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import joblib

df = pd.read_csv("../data/antenna_dataset.csv")
X = df[["target_freq_ghz", "dielectric_constant", "substrate_height_mm"]]
y = df[["patch_length_mm", "patch_width_mm", "bandwidth_percent"]]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = joblib.load("../data/antenna_model.pkl")
preds = model.predict(X_test)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
titles = ["Patch Length (mm)", "Patch Width (mm)", "Bandwidth (%)"]

for i, ax in enumerate(axes):
    actual = y_test.iloc[:, i]
    predicted = preds[:, i]
    ax.scatter(actual, predicted, s=8, alpha=0.4, color="#1F3864")
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    ax.plot(lims, lims, 'r--', linewidth=1, label="Perfect prediction")
    ax.set_xlabel(f"Actual {titles[i]}")
    ax.set_ylabel(f"Predicted {titles[i]}")
    ax.set_title(titles[i])
    ax.legend(fontsize=8)

plt.suptitle("AI-Predicted vs Physics-Calculated Antenna Design Parameters", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/prediction_accuracy.png", dpi=150)
print("Saved plot to ../data/prediction_accuracy.png")
