import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score

# =====================
# CONFIG
# =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "test_data"     # a_fold1, a_fold2
FOLDS = ["a_fold1", "a_fold2", "a_fold3"]

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 5
LR = 1e-4

# =====================
# FEATURE EXTRACTION
# =====================
def extract_lld(wav, sr=16000):
    y, sr = librosa.load(wav, sr=sr)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    lld = np.vstack([mfcc, delta, delta2]).T   # [T, 39]
    return lld


# =====================
# DATASET
# =====================
class SpeechDS(Dataset):
    def __init__(self, fold, split):
        self.samples = []
        base = os.path.join(DATA_ROOT, fold, split)

        for cls in CLASSES:
            cls_path = os.path.join(base, cls)
            if not os.path.exists(cls_path):
                continue
            for f in os.listdir(cls_path):
                if f.endswith(".wav"):
                    self.samples.append(
                        (os.path.join(cls_path, f), CLASS_TO_ID[cls])
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav, label = self.samples[idx]
        feat = extract_lld(wav)
        return torch.tensor(feat, dtype=torch.float32), label


def pad_collate(batch):
    xs, ys = zip(*batch)
    lengths = [x.shape[0] for x in xs]
    max_len = max(lengths)

    padded = []
    for x in xs:
        pad = max_len - x.shape[0]
        padded.append(torch.nn.functional.pad(x, (0, 0, 0, pad)))

    return torch.stack(padded), torch.tensor(ys)


# =====================
# CNN + LSTM MODEL
# =====================
class CNN_LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(39, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.3)
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        # x: [B, T, 39]
        x = x.permute(0, 2, 1)       # [B, 39, T]
        x = self.cnn(x)              # [B, 64, T/2]
        x = x.permute(0, 2, 1)       # [B, T/2, 64]

        _, (h, _) = self.lstm(x)
        h = h[-1]                    # [B, 64]
        return self.fc(h)


# =====================
# TRAIN + EVAL
# =====================
def train_fold(fold):
    print(f"\n🔹 TRAINING {fold}")

    tr_ds = SpeechDS(fold, "Train")
    va_ds = SpeechDS(fold, "Validation")
    te_ds = SpeechDS(fold, "Test")

    tr = DataLoader(tr_ds, BATCH_SIZE, True, collate_fn=pad_collate)
    va = DataLoader(va_ds, BATCH_SIZE, False, collate_fn=pad_collate)
    te = DataLoader(te_ds, BATCH_SIZE, False, collate_fn=pad_collate)

    model = CNN_LSTM().to(DEVICE)

    # 🔥 CLASS-WEIGHTED LOSS (CRITICAL FIX)
    class_weights = torch.tensor([1.0, 2.5, 2.5]).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best_f1 = 0
    patience = 0

    for ep in range(EPOCHS):
        model.train()
        total_loss = 0

        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for x, y in va:
                x = x.to(DEVICE)
                out = model(x).argmax(1).cpu().numpy()
                preds.extend(out)
                gts.extend(y.numpy())

        f1 = f1_score(gts, preds, average="macro")
        print(f"{fold} | Epoch {ep+1} | Loss {total_loss:.2f} | Val F1 {f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            patience = 0
            best_model = model.state_dict()
        else:
            patience += 1
            if patience >= PATIENCE:
                print("⏹ Early stopping")
                break

    # TEST
    model.load_state_dict(best_model)
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for x, y in te:
            x = x.to(DEVICE)
            out = model(x).argmax(1).cpu().numpy()
            preds.extend(out)
            gts.extend(y.numpy())

    print(f"\n===== TEST RESULTS {fold} =====")
    print(classification_report(gts, preds, target_names=CLASSES))
    print("Accuracy:", accuracy_score(gts, preds))
    print("Macro F1:", f1_score(gts, preds, average="macro"))


# =====================
# RUN ALL FOLDS
# =====================
if __name__ == "__main__":
    for fold in FOLDS:
        train_fold(fold)
