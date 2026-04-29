import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocess import preprocess
from models import train_tfidf, train_word2vec, get_lexical, get_semantic, jaccard_similarity

# -------- LOAD DATA --------
df = pd.read_csv("dataset.csv")

# Use more data if PC allows
df = df.sample(5000, random_state=42)

# -------- PREPROCESS --------
df["Text1"] = df["Text1"].astype(str).apply(preprocess)
df["Text2"] = df["Text2"].astype(str).apply(preprocess)

# -------- SPLIT --------
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# -------- TRAIN MODELS --------
all_train_text = train_df["Text1"].tolist() + train_df["Text2"].tolist()
train_tfidf(all_train_text)
train_word2vec(all_train_text)

# -------- LABELS --------
y_train = train_df["Label"]
y_test = test_df["Label"]

# -------- FEATURE EXTRACTION --------
X_train = []
for _, row in train_df.iterrows():
    lex = get_lexical(row["Text1"], row["Text2"])
    sem = get_semantic(row["Text1"], row["Text2"])
    jac = jaccard_similarity(row["Text1"], row["Text2"])
    X_train.append([lex, sem, jac])

X_test = []
for _, row in test_df.iterrows():
    lex = get_lexical(row["Text1"], row["Text2"])
    sem = get_semantic(row["Text1"], row["Text2"])
    jac = jaccard_similarity(row["Text1"], row["Text2"])
    X_test.append([lex, sem, jac])

# -------- FEATURE SCALING (VERY IMPORTANT) --------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------- SVM CLASSIFIER --------
clf = SVC(kernel="rbf")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

# -------- RESULTS --------
print("\nMODEL PERFORMANCE (Lexical + Semantic + Jaccard + SVM)")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))