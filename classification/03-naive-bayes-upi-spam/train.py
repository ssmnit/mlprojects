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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load SMS & UPI message dataset
df = pd.read_csv(os.path.join(BASE_DIR, "data.csv"))
X = df["message"]
y = df["label"]  # 1 = Spam/Scam, 0 = Safe (Ham)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Build TF-IDF + Multinomial Naive Bayes Pipeline (alpha=1.0 is Laplace Smoothing)
model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
    ("nb", MultinomialNB(alpha=1.0)),
])
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

# 3. Extract Top Spam Trigger Words using log-probability ratio
vec = model.named_steps["tfidf"]
nb = model.named_steps["nb"]
feature_names = np.array(vec.get_feature_names_out())
log_odds = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
top_spam_idx = np.argsort(log_odds)[-10:]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

# Left: Confusion Matrix Heatmap
im = axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(["Predicted Safe", "Predicted Scam"])
axes[0].set_yticklabels(["Actual Safe", "Actual Scam"])
axes[0].set_title("UPI/SMS Spam Confusion Matrix", fontweight="bold")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", color="#FACC15", fontsize=16, fontweight="bold")

# Right: Top 10 Scam Signal Words
axes[1].barh(feature_names[top_spam_idx], log_odds[top_spam_idx], color="#F43F5E")
axes[1].set_title("Top 10 Scam Trigger Words (Log-Prob Ratio)", fontweight="bold")
axes[1].set_xlabel("Log P(word | Scam) - Log P(word | Safe)")
axes[1].grid(True, axis="x")

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "naive_bayes_spam_analysis.png"), dpi=160)
plt.close()

metrics = {
    "rows": int(len(df)),
    "spam_count": int(y.sum()),
    "ham_count": int((y == 0).sum()),
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 4),
    "recall": round(float(recall_score(y_test, y_pred)), 4),
    "f1": round(float(f1_score(y_test, y_pred)), 4),
}
print(json.dumps(metrics, indent=2))
