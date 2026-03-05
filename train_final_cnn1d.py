import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = ["A","E","I","O","U","PAPA","PIPI","PUPU","S0","S1"]

# =======================
# LLD FEATURE EXTRACTION
# =======================
def extract_lld_sequence(wav_path, sr=16000, n_mfcc=13):
    y, sr = librosa.load(wav_path, sr=sr)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    T = mfcc.shape[1]

    if T < 3:
        delta = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)
    else:
        width = min(9, T if T % 2 == 1 else T - 1)
        width = max(width, 3)
        delta = librosa.feature.delta(mfcc, width=width)
        delta2 = librosa.feature.delta(mfcc, order=2, width=width)

    lld = np.vstack([mfcc, delta, delta2])  # [39, T]
    return lld.T                            # [T, 39]


# =======================
# DATASET
# =======================
class LLDDataset(Dataset):
    def __init__(self, task, split):
        self.samples = []

        for fold in range(1, 6):
            base = f"data/{task}/fold{fold}/{split}"
            for label, cls in [(0, "Control"), (1, "Dysarthric")]:
                cls_path = os.path.join(base, cls)
                if not os.path.exists(cls_path):
                    continue
                for f in os.listdir(cls_path):
                    if f.endswith(".wav"):
                        self.samples.append(
                            (os.path.join(cls_path, f), label)
                        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav_path, label = self.samples[idx]
        lld = extract_lld_sequence(wav_path)
        return torch.tensor(lld, dtype=torch.float32), label


# =======================
# PAD COLLATE
# =======================
def pad_collate(batch):
    xs, ys = zip(*batch)
    lengths = [x.shape[0] for x in xs]
    max_len = max(lengths)

    padded = []
    for x in xs:
        pad = max_len - x.shape[0]
        padded.append(torch.nn.functional.pad(x, (0,0,0,pad)))

    return torch.stack(padded), torch.tensor(ys)


# =======================
# CNN-1D MODEL
# =======================
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(39, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = x.permute(0,2,1)  # [B, 39, T]
        x = self.net(x)
        x = x.squeeze(-1)
        return self.fc(x)


# =======================
# TRAIN + EVALUATE
# =======================
def train_final_cnn1d(task, epochs=15):
    print(f"\n🔹 Training FINAL CNN-1D → {task}")

    train_ds = LLDDataset(task, split="train")
    val_ds   = LLDDataset(task, split="validation")
    test_ds  = LLDDataset(task, split="test")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=pad_collate)
    test_loader  = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=pad_collate)

    model = CNN1D().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    # ---- TRAIN ----
    model.train()
    for ep in range(epochs):
        total = 0
        for x,y in train_loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"{task} | Epoch {ep+1}/{epochs} | Loss {total:.3f}")

    # ---- EVALUATE ----
    model.eval()
    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for x,y in test_loader:
            x = x.to(DEVICE)
            out = model(x)
            prob = torch.softmax(out, 1)[:,1].cpu().numpy()
            pred = torch.argmax(out,1).cpu().numpy()

            y_true.extend(y.numpy())
            y_pred.extend(pred)
            y_prob.extend(prob)

    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)

    print(f"✅ {task} | Accuracy {acc:.3f} | Recall {rec:.3f} | F1 {f1:.3f} | ROC-AUC {auc:.3f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), f"models/cnn1d_{task}.pth")


# =======================
# RUN ALL TASKS
# =======================
if __name__ == "__main__":
    for task in TASKS:
        train_final_cnn1d(task)
