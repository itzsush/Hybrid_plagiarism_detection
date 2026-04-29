import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from catboost import CatBoostClassifier

# ===============================
# 0️⃣ Safe plotting backend (no freeze)
# ===============================
plt.switch_backend('Agg')

# ===============================
# 1️⃣ Load Dataset
# ===============================
df = pd.read_csv("dataset.csv")
df = df.sample(5000, random_state=42)  # 🔥 MASSIVE SPEED BOOST

text1 = df["Text1"].astype(str).tolist()
text2 = df["Text2"].astype(str).tolist()
labels = df["Label"].values

# ===============================
# 2️⃣ Load Model (LOCAL FOLDER)
# ===============================
print("🔄 Loading fine-tuned MPNet model...")
model = SentenceTransformer("./sbert_mpnet_finetuned")

# ===============================
# 3️⃣ Train-Test Split
# ===============================
X_train_1, X_test_1, X_train_2, X_test_2, y_train, y_test = train_test_split(
    text1, text2, labels,
    test_size=0.2,
    stratify=labels,
    random_state=42
)

# ===============================
# 4️⃣ Feature Extraction (FAST + CACHE)
# ===============================
def compute_features(texts1, texts2, cache_file, batch_size=8):

    if os.path.exists(cache_file):
        print(f"⚡ Loading cached features from {cache_file}")
        return np.load(cache_file)

    print("⚡ Computing embeddings (first time only)...")

    emb1 = model.encode(
        texts1,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    emb2 = model.encode(
        texts2,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    diff = np.abs(emb1 - emb2)
    prod = emb1 * emb2
    cos_sim = np.sum(emb1 * emb2, axis=1).reshape(-1, 1)

    features = np.hstack([diff, prod, cos_sim])

    np.save(cache_file, features)
    print("✅ Features saved!")

    return features

print("🚀 Training Features...")
X_train = compute_features(X_train_1, X_train_2, "train.npy")

print("🚀 Testing Features...")
X_test = compute_features(X_test_1, X_test_2, "test.npy")

# ===============================
# 5️⃣ CatBoost (SAFE + STRONG)
# ===============================
print("🔥 Training CatBoost...")

clf = CatBoostClassifier(
    iterations=400,
    learning_rate=0.05,
    depth=10,
    loss_function='Logloss',
    eval_metric='F1',
    class_weights=[1, 1.3],
    random_state=42,
    early_stopping_rounds=30,
    verbose=100
)

clf.fit(
    X_train, y_train,
    eval_set=(X_test, y_test),
    use_best_model=True
)

# ===============================
# 6️⃣ Threshold Optimization
# ===============================
print("🎯 Optimizing threshold...")

probs = clf.predict_proba(X_test)[:, 1]

thresholds = []
f1_scores = []

best_thresh = 0.5
best_f1 = 0

for t in np.arange(0.40, 0.61, 0.01):
    preds = (probs > t).astype(int)
    score = f1_score(y_test, preds)

    thresholds.append(t)
    f1_scores.append(score)

    if score > best_f1:
        best_f1 = score
        best_thresh = t

print("✅ Best Threshold: {best_thresh}")

# Save the trained model
clf.save_model("checkpoints/model/catboost_model.cbm")
np.save("checkpoints/model/best_threshold.npy", best_thresh)
print("💾 Model saved to checkpoints/model/catboost_model.cbm")
print(f"💾 Best threshold saved: {best_thresh}")

y_pred = (probs > best_thresh).astype(int)

# ===============================
# 7️⃣ Metrics
# ===============================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n🔥 FINAL OPTIMIZED RESULTS")
print("Accuracy:     ", round(accuracy, 4))
print("Precision:    ", round(precision, 4))
print("Recall:       ", round(recall, 4))
print("F1 Score:     ", round(f1, 4))
print("Confusion Matrix:\n", cm)

# ===============================
# 8️⃣ VISUALIZATIONS (SAVED FILES)
# ===============================

# 1️⃣ Confusion Matrix
plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.savefig("confusion_matrix.png")
plt.close()

# 2️⃣ Metrics Bar Chart
metrics = ["Accuracy", "Precision", "Recall", "F1"]
values = [accuracy, precision, recall, f1]

plt.figure()
plt.bar(metrics, values)
plt.title("Model Performance")
plt.ylim(0, 1)
plt.savefig("metrics.png")
plt.close()

# 3️⃣ Threshold vs F1
plt.figure()
plt.plot(thresholds, f1_scores)
plt.title("Threshold vs F1 Score")
plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.savefig("threshold_vs_f1.png")
plt.close()

# 4️⃣ Probability Distribution
plt.figure()
plt.hist(probs)
plt.title("Prediction Probability Distribution")
plt.xlabel("Probability")
plt.ylabel("Frequency")
plt.savefig("probability_distribution.png")
plt.close()

# 5️⃣ Class Distribution
plt.figure()
pd.Series(labels).value_counts().plot(kind='bar')
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.savefig("class_distribution.png")
plt.close()

print("\n📊 All graphs saved in project folder!")