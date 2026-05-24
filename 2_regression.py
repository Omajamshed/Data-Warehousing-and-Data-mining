"""
=============================================================
DATA MINING - REGRESSION
Dataset: Data_restaurant.xlsx
Goal: Predict the Total bill amount using Linear Regression
      and Random Forest Regressor.
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
df = pd.read_excel("Data_restaurant.xlsx")
df["Hour"] = (df["Time"] * 24).round(0).astype(int) % 24

print("=" * 55)
print("REGRESSION - Restaurant Order Data")
print("=" * 55)
print(f"\nShape: {df.shape}")
print("\nTarget column 'Total' statistics:")
print(df["Total"].describe())

# ------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------------
le_item = LabelEncoder()
df["Item_Encoded"] = le_item.fit_transform(df["Item_Name"])

feature_cols = ["Qty", "Unit_Price", "Hour", "Item_Encoded"]
X = df[feature_cols]
y = df["Total"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Helper to print regression metrics
def print_metrics(name, y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"\n{name}")
    print(f"  MAE  : {mae:.2f}")
    print(f"  RMSE : {rmse:.2f}")
    print(f"  R²   : {r2:.4f}")
    return mae, rmse, r2

# ------------------------------------------------------------------
# 3. LINEAR REGRESSION
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("MODEL 1 — Linear Regression")
print("-" * 40)

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

mae_lr, rmse_lr, r2_lr = print_metrics("Linear Regression (Test set)", y_test, y_pred_lr)

print("\nCoefficients:")
for feat, coef in zip(feature_cols, lr.coef_):
    print(f"  {feat:15s}: {coef:+.4f}")
print(f"  Intercept      : {lr.intercept_:+.4f}")

# Cross-validation
cv_scores = cross_val_score(lr, X, y, cv=5, scoring="r2")
print(f"\n5-Fold CV R² scores: {cv_scores.round(4)}")
print(f"Mean CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Actual vs Predicted plot
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred_lr, alpha=0.7, color="royalblue", edgecolors="white")
max_val = max(y_test.max(), y_pred_lr.max())
plt.plot([0, max_val], [0, max_val], "r--", label="Perfect fit")
plt.xlabel("Actual Total (PKR)")
plt.ylabel("Predicted Total (PKR)")
plt.title("Linear Regression — Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("regression_lr_actual_vs_pred.png", dpi=150)
plt.close()
print("Saved: regression_lr_actual_vs_pred.png")

# Residual plot
residuals_lr = y_test - y_pred_lr
plt.figure(figsize=(6, 4))
plt.scatter(y_pred_lr, residuals_lr, alpha=0.7, color="royalblue", edgecolors="white")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Total")
plt.ylabel("Residual")
plt.title("Linear Regression — Residual Plot")
plt.tight_layout()
plt.savefig("regression_lr_residuals.png", dpi=150)
plt.close()
print("Saved: regression_lr_residuals.png")

# ------------------------------------------------------------------
# 4. RANDOM FOREST REGRESSOR
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("MODEL 2 — Random Forest Regressor")
print("-" * 40)

rfr = RandomForestRegressor(n_estimators=100, random_state=42)
rfr.fit(X_train, y_train)
y_pred_rfr = rfr.predict(X_test)

mae_rfr, rmse_rfr, r2_rfr = print_metrics("Random Forest Regressor (Test set)", y_test, y_pred_rfr)

cv_scores_rf = cross_val_score(rfr, X, y, cv=5, scoring="r2")
print(f"\n5-Fold CV R² scores: {cv_scores_rf.round(4)}")
print(f"Mean CV R²: {cv_scores_rf.mean():.4f} ± {cv_scores_rf.std():.4f}")

# Actual vs Predicted
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred_rfr, alpha=0.7, color="seagreen", edgecolors="white")
max_val = max(y_test.max(), y_pred_rfr.max())
plt.plot([0, max_val], [0, max_val], "r--", label="Perfect fit")
plt.xlabel("Actual Total (PKR)")
plt.ylabel("Predicted Total (PKR)")
plt.title("Random Forest Regressor — Actual vs Predicted")
plt.legend()
plt.tight_layout()
plt.savefig("regression_rf_actual_vs_pred.png", dpi=150)
plt.close()
print("Saved: regression_rf_actual_vs_pred.png")

# Feature importance
fi = pd.Series(rfr.feature_importances_, index=feature_cols).sort_values(ascending=False)
plt.figure(figsize=(6, 4))
fi.plot(kind="bar", color="seagreen")
plt.title("Random Forest — Feature Importance for Total Prediction")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("regression_rf_importance.png", dpi=150)
plt.close()
print("Saved: regression_rf_importance.png")

# ------------------------------------------------------------------
# 5. COMPARISON TABLE
# ------------------------------------------------------------------
print("\n" + "=" * 55)
print("MODEL COMPARISON SUMMARY")
print("=" * 55)
summary = pd.DataFrame({
    "Model"  : ["Linear Regression", "Random Forest Regressor"],
    "MAE"    : [mae_lr, mae_rfr],
    "RMSE"   : [rmse_lr, rmse_rfr],
    "R²"     : [r2_lr, r2_rfr],
})
print(summary.to_string(index=False))
print(
    "\nInterpretation: R² close to 1 means the model explains most of the\n"
    "variance in the Total. Lower MAE/RMSE = smaller average prediction error."
)
