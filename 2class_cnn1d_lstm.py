import os
import random
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

# =========================
# FIX RANDOMNESS (CRITICAL)
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "test_data"
FOLDS = ["a_fold1", "a_fold2", "a_fold3"]

CLASSES = ["Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SR = 16000
MAX_LEN = 3 * SR   # 3 seconds
BATCH_SIZE = 8
EPOCHS = 40
PATIENCE = 6

# =========================
# AUDIO UTILS
# =========================
def load_wav(path):
    y, _ = librosa.load(path, sr=SR)
    y = librosa.util.normalize(y)
    if len(y) >= MAX_LEN:
        return y[:MAX_LEN]
    return np.pad(y, (0, MAX_LEN - len(y)))

# =========================
# DATASET
# =========================
class RawAudioDataset(Dataset):
    def __init__(self, base, split):
        self.samples = []
        for cls in CLASSES:
            p = os.path.join(base, split, cls)
            if not os.path.exists(p):
                continue
            for f in os.listdir(p):
                if f.endswith(".wav"):
                    self.samples.append((os.path.join(p, f), CLASS_TO_ID[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav, label = self.samples[idx]
        y = load_wav(wav)
        return torch.tensor(y, dtype=torch.float32), label

# =========================
# CNN-1D + LSTM MODEL
# =========================
class CNN1D_LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = x.unsqueeze(1)          # [B, 1, T]
        x = self.cnn(x)             # [B, 64, T']
        x = x.permute(0, 2, 1)      # [B, T', 64]
        x, _ = self.lstm(x)         # [B, T', 128]
        x = x.mean(dim=1)           # temporal pooling
        return self.fc(x)

# =========================
# TRAIN + EVAL
# =========================
def train_fold(fold):
    print(f"\n🔹 TRAINING {fold}")

    base = os.path.join(DATA_ROOT, fold)

    train_ds = RawAudioDataset(base, "Train")
    val_ds   = RawAudioDataset(base, "Validation")
    test_ds  = RawAudioDataset(base, "Test")

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds, BATCH_SIZE)
    test_loader  = DataLoader(test_ds, BATCH_SIZE)

    model = CNN1D_LSTM().to(DEVICE)

    # class-weighted loss (IMPORTANT)
    labels = [y for _, y in train_ds.samples]
    counts = np.bincount(labels)
    weights = torch.tensor(1.0 / counts, dtype=torch.float32).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    best_f1 = 0
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

        # validation
        model.eval()
        preds, gold = [], []
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x.to(DEVICE))
                preds.extend(out.argmax(1).cpu().numpy())
                gold.extend(y.numpy())

        f1 = f1_score(gold, preds, average="macro")
        print(f"{fold} | Epoch {epoch} | Val F1 {f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            patience = 0
            best_state = model.state_dict()
        else:
            patience += 1
            if patience >= PATIENCE:
                print("⏹ Early stopping")
                break

    # =========================
    # TEST
    # =========================
    model.load_state_dict(best_state) # type: ignore
    model.eval()

    preds, gold = [], []
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(DEVICE))
            preds.extend(out.argmax(1).cpu().numpy())
            gold.extend(y.numpy())

    print(f"\n===== TEST RESULTS {fold} =====")
    print(classification_report(gold, preds, target_names=CLASSES))
    print("Accuracy:", accuracy_score(gold, preds))
    print("Macro F1:", f1_score(gold, preds, average="macro"))
    print("Confusion Matrix:\n", confusion_matrix(gold, preds))

# =========================
# RUN ALL FOLDS
# =========================
if __name__ == "__main__":
    for fold in FOLDS:
        train_fold(fold)
