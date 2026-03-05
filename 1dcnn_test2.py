# ============================================================
# Dysarthria Detection – CNN + BiLSTM (Corrected Pipeline)
# ============================================================

import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm

# -----------------------
# CONFIG
# -----------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000
N_MELS = 40
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-4

TASKS = ["A","E","I","O","U","PAPA","PIPI","PUPU","S0","S1"]

# -----------------------
# FEATURE EXTRACTION
# Log-Mel + Δ + Δ²  → 120 dims
# -----------------------
def extract_features(wav_path):
    y, _ = librosa.load(wav_path, sr=SR)
    y = librosa.util.normalize(y)

    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS, n_fft=400, hop_length=160
    )
    logmel = librosa.power_to_db(mel)

    delta = librosa.feature.delta(logmel)
    delta2 = librosa.feature.delta(logmel, order=2)

    feat = np.concatenate([logmel, delta, delta2], axis=0)  # [120, T]
    return feat.T.astype(np.float32)                        # [T, 120]


# -----------------------
# DATASET (Speaker-safe folds)
# -----------------------
class DysarthriaDataset(Dataset):
    def __init__(self, task, folds, split):
        self.samples = []

        for fold in folds:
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
        path, label = self.samples[idx]
        feat = extract_features(path)
        return torch.tensor(feat), label


# -----------------------
# PAD + LENGTH MASKING
# -----------------------
def collate_fn(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([x.shape[0] for x in xs])

    max_len = lengths.max()
    feat_dim = xs[0].shape[1]

    padded = torch.zeros(len(xs), max_len, feat_dim)
    for i, x in enumerate(xs):
        padded[i, :x.shape[0]] = x

    return padded, lengths, torch.tensor(ys)


# -----------------------
# CNN + BiLSTM MODEL
# -----------------------
class CNN_BiLSTM(nn.Module):
    def __init__(self, feat_dim=120):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(feat_dim, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(256, 2)

    def forward(self, x, lengths):
        # x: [B, T, F]
        x = x.permute(0, 2, 1)      # [B, F, T]
        x = self.cnn(x)
        x = x.permute(0, 2, 1)      # [B, T, 128]

        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)

        # Masked mean pooling
        mask = torch.arange(out.size(1), device=out.device)
        mask = mask < lengths.unsqueeze(1)
        out = out * mask.unsqueeze(2)

        pooled = out.sum(dim=1) / lengths.unsqueeze(1)
        return self.fc(pooled)


# -----------------------
# TRAIN / VALIDATE / TEST
# -----------------------
def run_experiment(task, test_fold):
    train_folds = [f for f in range(1,6) if f != test_fold]
    val_fold = train_folds.pop()

    train_ds = DysarthriaDataset(task, train_folds, "train")
    val_ds   = DysarthriaDataset(task, [val_fold], "validation")
    test_ds  = DysarthriaDataset(task, [test_fold], "test")

    train_loader = DataLoader(train_ds, BATCH_SIZE, True, collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds, BATCH_SIZE, False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds, BATCH_SIZE, False, collate_fn=collate_fn)

    model = CNN_BiLSTM().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = 0.0
    best_path = f"best_{task}_fold{test_fold}.pth"

    # ---- TRAIN + VALIDATE ----
    for epoch in range(EPOCHS):
        model.train()
        for x, l, y in train_loader:
            x, l, y = x.to(DEVICE), l.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x, l), y)
            loss.backward()
            opt.step()

        # Validation
        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for x, l, y in val_loader:
                out = model(x.to(DEVICE), l.to(DEVICE))
                yp.extend(torch.argmax(out,1).cpu())
                yt.extend(y)

        f1 = f1_score(yt, yp)
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), best_path)

    # ---- FINAL TEST (UNSEEN DATA) ----
    model.load_state_dict(torch.load(best_path))
    model.eval()

    yt, yp, prob = [], [], []
    with torch.no_grad():
        for x, l, y in test_loader:
            out = model(x.to(DEVICE), l.to(DEVICE))
            p = torch.softmax(out,1)[:,1].cpu()
            yp.extend(torch.argmax(out,1).cpu())
            yt.extend(y)
            prob.extend(p)

    print(
        f"{task} | Fold {test_fold} | "
        f"ACC {accuracy_score(yt,yp):.3f} | "
        f"REC {recall_score(yt,yp):.3f} | "
        f"F1 {f1_score(yt,yp):.3f} | "
        f"AUC {roc_auc_score(yt,prob):.3f}"
    )


# -----------------------
# RUN ALL TASKS
# -----------------------
if __name__ == "__main__":
    for task in TASKS:
        for fold in range(1,6):
            run_experiment(task, fold)
