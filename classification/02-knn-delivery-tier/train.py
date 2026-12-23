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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df.drop("fast_delivery", axis=1)
y = df["fast_delivery"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Experiment A: KNN WITHOUT Feature Scaling (Trap!)
knn_raw = KNeighborsClassifier(n_neighbors=7, metric="euclidean")
knn_raw.fit(X_train, y_train)
raw_acc = accuracy_score(y_test, knn_raw.predict(X_test))

# 3. Experiment B: KNN WITH StandardScaler
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 4. Sweep K from 1 to 29 (odd values) to find optimal K
k_values = list(range(1, 30, 2))
euc_accs, man_accs = [], []
for k in k_values:
    m_euc = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_train_sc, y_train)
    m_man = KNeighborsClassifier(n_neighbors=k, metric="manhattan").fit(X_train_sc, y_train)
    euc_accs.append(accuracy_score(y_test, m_euc.predict(X_test_sc)))
    man_accs.append(accuracy_score(y_test, m_man.predict(X_test_sc)))

best_idx = int(np.argmax(euc_accs))
best_k = k_values[best_idx]
best_knn = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean").fit(X_train_sc, y_train)
scaled_preds = best_knn.predict(X_test_sc)
scaled_acc = accuracy_score(y_test, scaled_preds)
scaled_f1 = f1_score(y_test, scaled_preds)

# Plot: Scaling Impact + Optimal K Curve
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

# Left: Unscaled vs Scaled Bar Chart
bars = axes[0].bar(
    ["Without Scaling\n(Raw Features)", f"With StandardScaler\n(K={best_k})"],
    [raw_acc * 100, scaled_acc * 100],
    color=["#F43F5E", "#10B981"],
    width=0.52,
)
axes[0].set_ylim(0, 108)
axes[0].set_ylabel("Test Accuracy (%)")
axes[0].set_title("Why Feature Scaling is Mandatory for KNN", fontweight="bold")
axes[0].grid(True, axis="y")
for bar in bars:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}%", ha="center", fontweight="bold")

# Right: K Elbow Curve (Euclidean vs Manhattan)
axes[1].plot(k_values, [a * 100 for a in euc_accs], marker="o", color="#38BDF8", linewidth=2.2, label="Euclidean (L2)")
axes[1].plot(k_values, [a * 100 for a in man_accs], marker="s", color="#FACC15", linewidth=2.0, linestyle="--", label="Manhattan (L1)")
axes[1].axvline(best_k, color="#10B981", linestyle=":", linewidth=1.6, label=f"Best K = {best_k}")
axes[1].set_title("Choosing Optimal K (Bias-Variance Balance)", fontweight="bold")
axes[1].set_xlabel("Number of Neighbors (K)")
axes[1].set_ylabel("Test Accuracy (%)")
axes[1].grid(True)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "knn_scaling_and_k_curve.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "unscaled_accuracy": round(float(raw_acc), 4),
    "best_k": int(best_k),
    "scaled_accuracy": round(float(scaled_acc), 4),
    "scaled_f1": round(float(scaled_f1), 4),
    "accuracy_gain_pct": round(float((scaled_acc - raw_acc) * 100), 2),
}
print(json.dumps(metrics, indent=2))
