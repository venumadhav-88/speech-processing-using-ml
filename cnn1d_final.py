import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c:i for i,c in enumerate(CLASSES)}

DATA_ROOT = "test_data"
FOLDS = ["a_fold1"]
EPOCHS = 20
BATCH_SIZE = 16

# =====================
# LLD EXTRACTION
# =====================
def extract_lld(wav):
    y, sr = librosa.load(wav, sr=16000)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    return np.vstack([mfcc, delta, delta2]).T  # [T, 39]

# =====================
# DATASET
# =====================
class SpeechDS(Dataset):
    def __init__(self, split):
        self.data = []
        for fold in FOLDS:
            base = os.path.join(DATA_ROOT, fold, split)
            for cls in CLASSES:
                p = os.path.join(base, cls)
                if not os.path.exists(p): continue
                for f in os.listdir(p):
                    if f.endswith(".wav"):
                        self.data.append((os.path.join(p,f), CLASS_TO_ID[cls]))

    def __len__(self): return len(self.data)

    def __getitem__(self, i):
        wav, y = self.data[i]
        x = extract_lld(wav)
        return torch.tensor(x, dtype=torch.float32), y

def pad_collate(batch):
    xs, ys = zip(*batch)
    T = max(x.shape[0] for x in xs)
    xs = [torch.nn.functional.pad(x, (0,0,0,T-x.shape[0])) for x in xs]
    return torch.stack(xs), torch.tensor(ys)

# =====================
# CNN-1D MODEL
# =====================
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(39, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, 3)

    def forward(self, x):
        x = x.permute(0,2,1)
        z = self.encoder(x).squeeze(-1)
        return self.fc(z), z

# =====================
# TRAIN
# =====================
def train():
    tr = DataLoader(SpeechDS("Train"), BATCH_SIZE, True, collate_fn=pad_collate)
    va = DataLoader(SpeechDS("Validation"), BATCH_SIZE, False, collate_fn=pad_collate)

    model = CNN1D().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = 0
    for e in range(EPOCHS):
        model.train()
        for x,y in tr:
            x,y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out,_ = model(x)
            loss = loss_fn(out,y)
            loss.backward()
            opt.step()

        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x,y in va:
                x = x.to(DEVICE)
                o,_ = model(x)
                ps += o.argmax(1).cpu().tolist()
                ys += y.tolist()

        f1 = f1_score(ys, ps, average="macro")
        print(f"Epoch {e+1} | Val Macro-F1: {f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "models/cnn1d_final.pth")

    print("✅ CNN-1D saved")

if __name__ == "__main__":
    train()
