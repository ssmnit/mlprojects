import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CodeCraft Academy Dark Plot Theme
plt.rcParams.update({
    "figure.facecolor": "#0B0E14",
    "axes.facecolor": "#121722",
    "axes.edgecolor": "#2A3447",
    "axes.labelcolor": "#E2E8F0",
    "text.color": "#F8FAFC",
    "xtick.color": "#94A3B8",
    "ytick.color": "#94A3B8",
    "grid.color": "#1E293B",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "legend.facecolor": "#0F172A",
    "legend.edgecolor": "#334155",
    "font.size": 11,
})
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df.drop("placed", axis=1)
y = df["placed"]

# 2. Stratified train-test split (keeps class ratio identical)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build Pipeline: StandardScaler + Logistic Regression (L2 regularization)
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)

# 4. Predict probabilities and evaluate default threshold (0.50)
y_prob = model.predict_proba(X_test)[:, 1]
y_pred_default = (y_prob >= 0.50).astype(int)

# 5. Threshold tuning: compare thresholds from 0.20 to 0.80
thresholds = np.linspace(0.20, 0.80, 61)
precisions, recalls, f1s = [], [], []
for t in thresholds:
    preds = (y_prob >= t).astype(int)
    precisions.append(precision_score(y_test, preds, zero_division=0))
    recalls.append(recall_score(y_test, preds, zero_division=0))
    f1s.append(f1_score(y_test, preds, zero_division=0))

best_idx = int(np.argmax(f1s))
best_thresh = float(thresholds[best_idx])

# Plot 1: Sigmoid Probability Curve (sorted predicted probabilities)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
z_vals = model.decision_function(X_test)
order = np.argsort(z_vals)
axes[0].plot(z_vals[order], y_prob[order], color="#38BDF8", linewidth=2.5, label="Sigmoid P(y=1 | z)")
axes[0].scatter(z_vals, y_test, c=y_test, cmap="cool", alpha=0.45, s=22, label="Actual Labels (0/1)")
axes[0].axhline(0.50, color="#FACC15", linestyle="--", linewidth=1.4, label="Default Threshold = 0.50")
axes[0].set_title("Logistic Regression Sigmoid Curve", fontweight="bold")
axes[0].set_xlabel("Linear Score z = w^T x + b")
axes[0].set_ylabel("Predicted Placement Probability")
axes[0].grid(True)
axes[0].legend(fontsize=9)

# Plot 2: Threshold Tuning (Precision vs Recall vs F1)
axes[1].plot(thresholds, precisions, color="#38BDF8", linewidth=2.2, label="Precision")
axes[1].plot(thresholds, recalls, color="#10B981", linewidth=2.2, label="Recall")
axes[1].plot(thresholds, f1s, color="#FACC15", linewidth=2.5, label="F1-Score")
axes[1].axvline(best_thresh, color="#F43F5E", linestyle="--", linewidth=1.5, label=f"Best F1 Threshold = {best_thresh:.2f}")
axes[1].set_title("Decision Threshold Trade-off", fontweight="bold")
axes[1].set_xlabel("Classification Threshold")
axes[1].set_ylabel("Score")
axes[1].grid(True)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "sigmoid_and_threshold.png"), dpi=160)
plt.close()

# Plot 3: Feature Coefficients (Impact on Log-Odds)
coefs = model.named_steps["clf"].coef_[0]
fig, ax = plt.subplots(figsize=(8, 4.2))
colors = ["#10B981" if c > 0 else "#F43F5E" for c in coefs]
bars = ax.barh(X.columns, coefs, color=colors)
ax.axvline(0, color="#94A3B8", linewidth=1)
ax.set_title("Feature Impact on Placement Log-Odds (Standardized)", fontweight="bold")
ax.set_xlabel("Logistic Regression Weight (w)")
ax.grid(True, axis="x")
for bar, val in zip(bars, coefs):
    ax.text(val + 0.04, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "feature_weights.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "positive_rate": round(float(y.mean()), 4),
    "accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
    "precision": round(float(precision_score(y_test, y_pred_default)), 4),
    "recall": round(float(recall_score(y_test, y_pred_default)), 4),
    "f1": round(float(f1_score(y_test, y_pred_default)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    "log_loss": round(float(log_loss(y_test, y_prob)), 4),
    "best_threshold": round(best_thresh, 2),
    "best_f1": round(float(f1s[best_idx]), 4),
}
print(json.dumps(metrics, indent=2))
