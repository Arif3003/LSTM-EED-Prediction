# LSTM-EED-Prediction

Surrogate forecasting of **elastic energy density** (a dendrite-induced crack damage indicator in solid-state electrolytes) from phase-field multiphysics simulation trajectories (`time`, `hydrostatic pressure`, `von Mises stress`, `lithium deposition`).

## Approach & Validation
- **Leakage-free preprocessing:** `StandardScaler` fit strictly on the training split (85/15 chronological split, 15-step window).
- **Residual LSTM architecture:** Stacked `LSTM(64) -> LSTM(32) -> Dense(64) -> Dropout(0.1) -> Dense(1)` predicting step increments ($\Delta y$) with `EarlyStopping` and `ReduceLROnPlateau`.
- **Held-out Test Metrics:** `R² = 0.8020`, `MAE = 0.1132 × 10³ J/m³`, `RMSE = 0.1157 × 10³ J/m³`.

**Stack:** Python, TensorFlow/Keras, Scikit-learn, NumPy, Pandas, Matplotlib.
