# 03. Naive Bayes — Indian SMS & UPI Scam Detector

> **Fast probabilistic text classification using TF-IDF, Bayes' Theorem, and Laplace Smoothing.**  
> Part of **CodeCraft Academy (`@learncodecraft`)** — [Live Notes & Reels Website](https://ssmnit.github.io/codecraft-academy/) | [Back to Classification Index](../README.md)

---

## 1. Real-World Problem & Intuition

Indian mobile users receive fake KYC expiry alerts, lottery messages, and UPI cashback scam links every day. **Multinomial Naive Bayes** is the classic real-time baseline for text classification: it turns every SMS into word-importance numbers using **TF-IDF**, applies **Bayes' Theorem** to score scam vs. safe probability, and runs in milliseconds.

---

## 2. Dataset Overview (`data.csv`)

This folder includes a clean, self-contained dataset (`data.csv`) with **650 rows** so you can run the code immediately with zero download errors.

### Feature Schema
| Column | Type / Range | Description |
|---|---|---|
| `message` | Text (String) | Raw SMS or UPI notification message |
| `label` *(Target)* | Binary (`0` / `1`) | `1` = Scam / Spam, `0` = Safe Message (Ham) |

### Sample Rows (First 5 Records)
| message | label |
| --- | --- |
| Mom called, please pick up milk and vegetables on yo... | 0 |
| Lottery Winner Alert! Your mobile number won Rs 5000... | 1 |
| Your UPI payment of Rs 2400 to Sharma Kirana Store w... | 0 |
| Hey, are we still meeting at the library at 5:15 PM ... | 0 |
| Electricity bill overdue! Power will be disconnected... | 1 |

---

## 3. Core Math & Equations

1. **Bayes' Theorem for Text Classification:**

$$
P(y \mid \mathbf{x}) = \frac{P(y) \, P(\mathbf{x} \mid y)}{P(\mathbf{x})}
$$

2. **Naive Conditional Independence Assumption:** Assuming words $w_1, w_2, \dots, w_k$ appear independently given the class $y$:

$$
P(y \mid w_1, \dots, w_k) \propto P(y) \prod_{j=1}^{k} P(w_j \mid y)
$$

3. **Log-Space Stability (avoiding tiny floating-point underflow):**

$$
\hat{y} = \arg\max_{y} \left[ \ln P(y) + \sum_{j=1}^{k} \ln P(w_j \mid y) \right]
$$

4. **Laplace Smoothing ($\alpha = 1$):** Prevents a single unseen word from turning the entire product into zero:

$$
P(w_j \mid y) = \frac{\text{count}(w_j, y) + \alpha}{\text{total words in class } y + \alpha \cdot |V|}
$$

---

## 4. Code Walkthrough (`train.py` & `notebook.ipynb`)

- **Step 1 — Text Vectorization (`TfidfVectorizer`):** Converts raw SMS strings into numeric unigram + bigram (`ngram_range=(1, 2)`) features while removing common English stop words.
- **Step 2 — Multinomial Naive Bayes (`MultinomialNB(alpha=1.0)`):** Learns class priors and word likelihoods with Laplace smoothing (`alpha=1.0`).
- **Step 3 — Interpretability (`feature_log_prob_`):** Computes $\ln P(\text{word} \mid \text{Scam}) - \ln P(\text{word} \mid \text{Safe})$ to reveal the exact top 10 scam trigger words.
- **Step 4 — Visuals:** Saves `plots/naive_bayes_spam_analysis.png` showing the Confusion Matrix and top scam trigger words.

---

## 5. Verified Results & Visual Plots

| Metric | Value |
|---|---|
| Dataset Size | **650 messages** (300 Scam, 350 Safe) |
| Test Accuracy | **100.00%** |
| Precision / Recall / F1 | **1.000** / **1.000** / **1.000** |

![Naive Bayes Spam Analysis](plots/naive_bayes_spam_analysis.png)

---

## 6. Top 3 ML Interview Trap Questions

<details>
<summary><strong>Q1. Why is Laplace Smoothing (`alpha`) critical in Naive Bayes?</strong></summary>

If a test message contains a word that never appeared in the training spam class, its probability $P(w \mid \text{Spam}) = 0$, which wipes out the entire product to zero. Adding $\alpha$ (usually `1.0`) ensures no probability is ever exactly zero.
</details>

<details>
<summary><strong>Q2. When should you choose GaussianNB vs. MultinomialNB vs. BernoulliNB?</strong></summary>

Use **GaussianNB** for continuous numeric features (assuming normal distribution), **MultinomialNB** for word counts / TF-IDF frequencies, and **BernoulliNB** for binary presence/absence (0/1) features.
</details>

<details>
<summary><strong>Q3. Why does Naive Bayes still perform surprisingly well even though words are NOT actually independent?</strong></summary>

For classification, we only need the **highest-ranking class** (argmax), not perfectly calibrated probabilities. Even if independence is violated, the winning class usually stays on top.
</details>

---

## 7. How to Run Locally or in Google Colab

```bash
# 1. Install dependencies (from repo root)
pip install -r ../../requirements.txt

# 2. Run the training & visualization script
python train.py
```

Or open [`notebook.ipynb`](notebook.ipynb) directly in **Jupyter Notebook / VS Code / Google Colab** to experiment cell by cell.
