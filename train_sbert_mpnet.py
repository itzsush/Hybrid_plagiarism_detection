import pandas as pd
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# -------- LOAD DATA --------
df = pd.read_csv("dataset.csv")
df = df.sample(5000, random_state=42)  # optional subset

# -------- PREPROCESS --------
from preprocess import preprocess
df["Text1"] = df["Text1"].astype(str).apply(preprocess)
df["Text2"] = df["Text2"].astype(str).apply(preprocess)

# -------- CREATE INPUT EXAMPLES --------
train_examples = []
for _, row in df.iterrows():
    train_examples.append(InputExample(texts=[row["Text1"], row["Text2"]], label=float(row["Label"])))

# -------- LOAD MODEL --------
model = SentenceTransformer("all-mpnet-base-v2")

# -------- DATALOADER & LOSS --------
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.CosineSimilarityLoss(model)

# -------- TRAIN --------
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=2,
    warmup_steps=100,
    show_progress_bar=True
)

# -------- SAVE FINE-TUNED MODEL --------
model.save("sbert_mpnet_finetuned")