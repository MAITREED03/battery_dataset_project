# NASA Battery Dataset Analysis

This project analyzes the NASA battery dataset, performing EIS impedance visualization, dQ/dV analysis, capacity fade tracking, and machine learning for capacity prediction.

## Project Structure

- `data/` — Contains all battery cycle CSV files (e.g., 00005.csv, 00006.csv, ...)
- `output/` — Generated plots and analysis results
- `scripts/battery_analysis.py` — Main analysis script

## How to Run

1. Place all CSV files from the NASA battery dataset in the `data/` folder.
2. Ensure you have Python 3.8+ and the required packages installed:
   - numpy
   - pandas
   - matplotlib
   - seaborn
   - scikit-learn
   - scipy
3. Run the analysis script:
   ```bash
   python scripts/battery_analysis.py
   ```
4. Results will be saved in the `output/` folder:
   - `task_a_3d_eis.png` — 3D EIS Impedance Plot
   - `task_b_dqdv.png` — dQ/dV Analysis with Peaks
   - `voltage_vs_soc.png` — Voltage vs State of Charge
   - `capacity_fade.png` — Capacity Fade with Cycling
   - `feature_importance.png` — ML Feature Importance
   - `predictions.png` — ML Predictions vs Actual

## Script Overview

- Loads and concatenates all CSVs in `data/`
- Adds a `Cycle` column from the filename
- Computes capacity, impedance, and other features
- Generates visualizations for EIS, dQ/dV, SOC, and capacity fade
- Trains Random Forest and Gradient Boosting models for capacity prediction

## Notes
- The script expects NASA's original column names: `Voltage_measured`, `Current_measured`, `Temperature_measured`, `Time`.
- If your data format differs, adjust the script accordingly.
"""
### NOTE ON TASK A (EIS):

True Electrochemical Impedance Spectroscopy (EIS) requires
frequency-domain excitation and complex impedance data
(Z_real, Z_imag vs frequency).

The provided dataset contains only time-domain voltage and
current measurements.

Therefore, a proxy impedance visualization is used here
(V/I) to show how apparent resistance-like behavior evolves
with aging cycles. This is NOT a true EIS measurement, but a
visual proxy for comparative analysis.
"""


## License
This project is for educational and research purposes only.

Author = Moitri Dey
