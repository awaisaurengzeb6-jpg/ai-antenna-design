"""
Generate a training dataset of (target frequency, substrate properties)
-> (patch dimensions, bandwidth) using real antenna design equations.

This simulates what you'd otherwise get from running hundreds of
EM simulations (e.g. in HFSS/CST) — except it's instant and free,
using validated closed-form microstrip patch equations.
"""

import numpy as np
import pandas as pd
from antenna_physics import patch_length, resonant_frequency_from_dims, approx_bandwidth_percent

np.random.seed(42)

N = 8000

# Realistic design ranges
freq_ghz = np.random.uniform(1.0, 6.0, N)          # target frequency: 1-6 GHz (covers WiFi, telecom bands)
er = np.random.uniform(2.2, 4.4, N)                 # common substrate dielectric constants (e.g. FR4 ~4.4, Rogers ~2.2)
h_mm = np.random.uniform(0.5, 3.0, N)                # substrate thickness in mm

rows = []
for f_ghz, er_i, h_i in zip(freq_ghz, er, h_mm):
    fr = f_ghz * 1e9
    h = h_i * 1e-3
    L, W, er_eff = patch_length(fr, er_i, h)

    if L <= 0 or W <= 0:
        continue  # skip physically invalid combos

    actual_fr = resonant_frequency_from_dims(L, W, er_i, h)
    bw = approx_bandwidth_percent(h, er_i, W, L)

    rows.append({
        "target_freq_ghz": f_ghz,
        "dielectric_constant": er_i,
        "substrate_height_mm": h_i,
        "patch_length_mm": L * 1000,
        "patch_width_mm": W * 1000,
        "actual_freq_ghz": actual_fr / 1e9,
        "bandwidth_percent": bw,
    })

df = pd.DataFrame(rows)
df.to_csv("../data/antenna_dataset.csv", index=False)
print(f"Generated {len(df)} valid antenna designs")
print(df.head())
print(df.describe())
