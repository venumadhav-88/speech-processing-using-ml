# =====================
# REPRODUCIBILITY
# =====================
import os
import random
import numpy as np
import torch

seed = 42
os.environ["PYTHONHASHSEED"] = str(seed)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =====================
# IMPORTS
# =====================
import librosa
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

# =====================
# CONFIG
# =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "test_data"
FOLDS = ["a_fold1", "a_fold2", "a_fold3"]

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SR = 16000
MAX_LEN = 3 * SR
BATCH_SIZE = 32
EPOCHS = 15

# =====================
# AUDIO UTILS
# =====================
def load_wav(path):
    y, _ = librosa.load(path, sr=SR)
    if len(y) >= MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))
    return y.astype(np.float32)

def wav_to_mel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=64, hop_length=512
    )
    mel = librosa.power_to_db(mel)
    return mel.astype(np.float32)

# =====================
# DATASETS
# =====================
class RawDataset(Dataset):
    def __init__(self, base, split):
        self.data = []
        for cls in CLASSES:
            p = os.path.join(base, split, cls)
            if not os.path.exists(p):
                continue
            for f in sorted(os.listdir(p)):  # SORTED (CRITICAL)
                if f.endswith(".wav"):
                    self.data.append((os.path.join(p, f), CLASS_TO_ID[cls]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        wav, label = self.data[i]
        return torch.from_numpy(load_wav(wav)), label


class MelDataset(Dataset):
    def __init__(self, base, split):
        self.data = []
        for cls in CLASSES:
            p = os.path.join(base, split, cls)
            if not os.path.exists(p):
                continue
            for f in sorted(os.listdir(p)):  # SORTED (CRITICAL)
                if f.endswith(".wav"):
                    self.data.append((os.path.join(p, f), CLASS_TO_ID[cls]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        wav, label = self.data[i]
        y = load_wav(wav)
        mel = wav_to_mel(y)
        return torch.from_numpy(mel).unsqueeze(0), label


# =====================
# CNN-1D RAW
# =====================
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, 3)

    def forward(self, x):
        x = x.unsqueeze(1)
        z = self.enc(x).squeeze(-1)
        return self.fc(z), z


# =====================
# CNN-2D MEL
# =====================
class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, 3)

    def forward(self, x):
        z = self.enc(x).view(x.size(0), -1)
        return self.fc(z), z


# =====================
# TRAIN FUNCTION
# =====================
def train_model(model, loader):
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    for _ in range(EPOCHS):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out, _ = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()


# =====================
# MAIN PIPELINE
# =====================
for fold in FOLDS:
    print(f"\n🔹 FOLD {fold}")

    base = os.path.join(DATA_ROOT, fold)

    raw_train = RawDataset(base, "Train")
    mel_train = MelDataset(base, "Train")

    raw_val = RawDataset(base, "Validation")
    mel_val = MelDataset(base, "Validation")

    raw_test = RawDataset(base, "Test")
    mel_test = MelDataset(base, "Test")

    raw_loader = DataLoader(raw_train, BATCH_SIZE, shuffle=True, drop_last=True)
    mel_loader = DataLoader(mel_train, BATCH_SIZE, shuffle=True, drop_last=True)

    cnn1d = CNN1D().to(DEVICE)
    cnn2d = CNN2D().to(DEVICE)

    print("Training CNN-1D (raw)")
    train_model(cnn1d, raw_loader)

    print("Training CNN-2D (mel)")
    train_model(cnn2d, mel_loader)

    cnn1d.eval()
    cnn2d.eval()

    def extract(ds_raw, ds_mel):
        X, y = [], []
        with torch.no_grad():
            for (wav, label), (mel, _) in zip(ds_raw, ds_mel):
                _, e1 = cnn1d(wav.unsqueeze(0).to(DEVICE))
                _, e2 = cnn2d(mel.unsqueeze(0).to(DEVICE))
                X.append(torch.cat([e1.cpu(), e2.cpu()], 1).numpy().squeeze())
                y.append(label)
        return np.array(X), np.array(y)

    Xtr, ytr = extract(raw_train, mel_train)
    Xva, yva = extract(raw_val, mel_val)
    Xte, yte = extract(raw_test, mel_test)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)
    Xte = scaler.transform(Xte)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, ytr)  # NO DATA LEAKAGE

    preds = clf.predict(Xte)

    print("\n===== TEST RESULTS =====")
    print(classification_report(yte, preds, target_names=CLASSES))
    print("Accuracy:", accuracy_score(yte, preds))
    print("Macro F1:", f1_score(yte, preds, average="macro"))
    print("Confusion Matrix:\n", confusion_matrix(yte, preds))