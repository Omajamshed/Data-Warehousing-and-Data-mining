"""
=============================================================
DATA MINING - CLASSIFICATION
Dataset: Data_restaurant.xlsx
Goal: Classify orders into spending categories (Low/Medium/High)
       using Decision Tree and Random Forest classifiers.
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
df = pd.read_excel("Data_restaurant.xlsx")

# Parse the fractional-day Time column into hour-of-day
df["Hour"] = (df["Time"] * 24).round(0).astype(int) % 24

print("=" * 55)
print("CLASSIFICATION - Restaurant Order Data")
print("=" * 55)
print(f"\nShape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn types:\n", df.dtypes)

# ------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------------
# Target: spending category based on Total
bins   = [0, 600, 2000, df["Total"].max() + 1]
labels = ["Low", "Medium", "High"]
df["Spending_Category"] = pd.cut(df["Total"], bins=bins, labels=labels)

print("\nClass distribution:")
print(df["Spending_Category"].value_counts())

# Encode Item_Name
le_item = LabelEncoder()
df["Item_Encoded"] = le_item.fit_transform(df["Item_Name"])

# Features
feature_cols = ["Qty", "Unit_Price", "Hour", "Item_Encoded"]
X = df[feature_cols]
y = df["Spending_Category"]

# ------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ------------------------------------------------------------------
# 4. DECISION TREE
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("MODEL 1 — Decision Tree")
print("-" * 40)

dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("\nDecision Tree Rules (depth ≤ 4):")
print(export_text(dt, feature_names=feature_cols))

print("Accuracy:", round(accuracy_score(y_test, y_pred_dt), 4))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))

# Confusion matrix
cm_dt = confusion_matrix(y_test, y_pred_dt, labels=labels)
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm_dt, annot=True, fmt="d", cmap="Blues",
    xticklabels=labels, yticklabels=labels
)
plt.title("Decision Tree — Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("classification_dt_confusion.png", dpi=150)
plt.close()
print("Saved: classification_dt_confusion.png")

# ------------------------------------------------------------------
# 5. RANDOM FOREST
# ------------------------------------------------------------------
print("\n" + "-" * 40)
print("MODEL 2 — Random Forest")
print("-" * 40)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, y_pred_rf), 4))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# Feature importance
fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
plt.figure(figsize=(6, 4))
fi.plot(kind="bar", color="steelblue")
plt.title("Random Forest — Feature Importance")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("classification_rf_importance.png", dpi=150)
plt.close()
print("Saved: classification_rf_importance.png")

# Confusion matrix
cm_rf = confusion_matrix(y_test, y_pred_rf, labels=labels)
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm_rf, annot=True, fmt="d", cmap="Greens",
    xticklabels=labels, yticklabels=labels
)
plt.title("Random Forest — Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("classification_rf_confusion.png", dpi=150)
plt.close()
print("Saved: classification_rf_confusion.png")

# ------------------------------------------------------------------
# 6. COMPARISON
# ------------------------------------------------------------------
print("\n" + "=" * 40)
print("MODEL COMPARISON")
print("=" * 40)
print(f"Decision Tree Accuracy : {accuracy_score(y_test, y_pred_dt):.4f}")
print(f"Random Forest Accuracy : {accuracy_score(y_test, y_pred_rf):.4f}")
print("\nConclusion: Random Forest typically outperforms a single tree")
print("because it averages multiple trees, reducing overfitting.")
