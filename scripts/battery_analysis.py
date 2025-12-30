
# NASA Battery Dataset Analysis for all CSVs in data folder
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score

sns.set(style="whitegrid")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load and concatenate all CSVs, add Cycle from filename
all_dfs = []
for fname in sorted(os.listdir(DATA_DIR)):
    if fname.lower().endswith('.csv'):
        fpath = os.path.join(DATA_DIR, fname)
        df = pd.read_csv(fpath)
        # Add Cycle from filename (e.g., 00005.csv -> 5)
        try:
            cycle_num = int(os.path.splitext(fname)[0])
        except Exception:
            cycle_num = -1
        df['Cycle'] = cycle_num
        all_dfs.append(df)

df = pd.concat(all_dfs, ignore_index=True)

# Standard NASA columns
cols = [
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "Time",
    "Cycle"
]
df = df[cols]
df = df.dropna().reset_index(drop=True)

# Derive Capacity (Ah) per cycle
df["dTime"] = df.groupby("Cycle")['Time'].diff().fillna(0)
df["dQ"] = df["Current_measured"] * df["dTime"] / 3600
df["Capacity"] = df.groupby("Cycle")["dQ"].cumsum()

# TASK A: 3D EIS PLOT (using Voltage/Current as proxy for impedance)
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    np.abs(df["Voltage_measured"] / (df["Current_measured"] + 1e-6)),
    -np.abs(df["Voltage_measured"] * np.sin(np.angle(df["Current_measured"] + 1j*0.1))),
    df["Cycle"],
    c=df["Cycle"],
    cmap="viridis",
    s=5,
    alpha=0.5
)
ax.set_xlabel("Re(Z) (Ω)")
ax.set_ylabel("Im(Z) (Ω)")
ax.set_zlabel("Cycle")
ax.set_title("3D EIS Plot: Impedance Evolution with Battery Aging")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/task_a_3d_eis.png", dpi=300)
plt.close()

# TASK B: dQ/dV ANALYSIS
df_sorted = df.sort_values(["Cycle", "Voltage_measured"])
dqdv = np.gradient(df_sorted["Capacity"], df_sorted["Voltage_measured"])
df_sorted["dQdV"] = dqdv
peaks, _ = find_peaks(dqdv, height=0.5)
plt.figure(figsize=(8, 6))
plt.plot(df_sorted["Voltage_measured"], dqdv, label="Charge")
plt.scatter(
    df_sorted.iloc[peaks]["Voltage_measured"],
    dqdv[peaks],
    marker="^",
    color="blue",
    label="Charge Peaks"
)
plt.xlabel("Voltage (V)")
plt.ylabel("dQ/dV (Ah/V)")
plt.title("Incremental Capacity Analysis with Peaks")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/task_b_dqdv.png", dpi=300)
plt.close()

# VOLTAGE vs SOC
soc = 100 * df_sorted["Capacity"] / df_sorted["Capacity"].max()
plt.figure(figsize=(8, 6))
plt.plot(soc, df_sorted["Voltage_measured"], label="Charge")
plt.xlabel("SOC (%)")
plt.ylabel("Voltage (V)")
plt.title("Voltage vs State of Charge")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/voltage_vs_soc.png", dpi=300)
plt.close()

# CAPACITY FADE
cap_fade = df.groupby("Cycle")["Capacity"].max()
plt.figure(figsize=(8, 6))
plt.plot(cap_fade.index, cap_fade.values, marker="o")
plt.xlabel("Cycle Number")
plt.ylabel("Capacity (Ah)")
plt.title("Capacity Fade with Cycling")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/capacity_fade.png", dpi=300)
plt.close()

# TASK C: ML MODELS (using available features)
features = [
    "Voltage_measured",
    "Current_measured",
    "Temperature_measured",
    "Cycle"
]
X = df[features]
y = df["Capacity"]
rf = RandomForestRegressor(n_estimators=200, random_state=42)
gb = GradientBoostingRegressor(random_state=42)
rf.fit(X, y)
gb.fit(X, y)
rf_pred = rf.predict(X)
gb_pred = gb.predict(X)
rf_r2 = r2_score(y, rf_pred)
gb_r2 = r2_score(y, gb_pred)

# FEATURE IMPORTANCE
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(x=rf.feature_importances_, y=features, ax=ax[0])
ax[0].set_title("Feature Importance (Random Forest)")
sns.barplot(x=gb.feature_importances_, y=features, ax=ax[1])
ax[1].set_title("Feature Importance (Gradient Boosting)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=300)
plt.close()

# PREDICTION vs ACTUAL
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].scatter(y, rf_pred)
ax[0].plot([y.min(), y.max()], [y.min(), y.max()], "r--")
ax[0].set_title(f"Random Forest: R² = {rf_r2:.4f}")
ax[0].set_xlabel("Actual Capacity (Ah)")
ax[0].set_ylabel("Predicted Capacity (Ah)")
ax[1].scatter(y, gb_pred)
ax[1].plot([y.min(), y.max()], [y.min(), y.max()], "r--")
ax[1].set_title(f"Gradient Boosting: R² = {gb_r2:.4f}")
ax[1].set_xlabel("Actual Capacity (Ah)")
ax[1].set_ylabel("Predicted Capacity (Ah)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/predictions.png", dpi=300)
plt.close()

print("✅ ALL TASKS COMPLETED SUCCESSFULLY")
