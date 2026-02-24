"""
Breast Cancer Prediction - Model Training Script
Dataset: Wisconsin Breast Cancer Dataset (sklearn)
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ── Load Data ──────────────────────────────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target  # 1 = benign, 0 = malignant

print(f"Dataset shape: {X.shape}")
print(f"Target distribution: Malignant={sum(y==0)}, Benign={sum(y==1)}")
print(f"Features: {list(data.feature_names)}\n")

# ── Train/Test Split ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Scaling ────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Train Models ───────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=10000, C=1.0),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM":                 SVC(kernel='rbf', probability=True, random_state=42),
}

results = {}
for name, model in models.items():
    use_scaled = name != "Random Forest"
    Xtr = X_train_sc if use_scaled else X_train_sc
    Xte = X_test_sc  if use_scaled else X_test_sc

    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    acc = accuracy_score(y_test, preds)
    cv  = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='accuracy').mean()
    results[name] = {"model": model, "accuracy": acc, "cv_accuracy": cv}

    print(f"── {name} ──")
    print(f"   Test Accuracy : {acc:.4f}")
    print(f"   CV Accuracy   : {cv:.4f}")
    print(classification_report(y_test, preds, target_names=["Malignant","Benign"]))

# ── Best Model ─────────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
print(f"\n✅ Best Model: {best_name} ({results[best_name]['accuracy']:.4f})")

# ── Save Artifacts ─────────────────────────────────────────────────────────────
artifacts = {
    "model":        best_model,
    "model_name":   best_name,
    "scaler":       scaler,
    "features":     list(data.feature_names),
    "target_names": list(data.target_names),
    "results":      {k: {"accuracy": v["accuracy"], "cv_accuracy": v["cv_accuracy"]}
                     for k, v in results.items()},
}

with open("model.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("✅ model.pkl saved successfully!")
