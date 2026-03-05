import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c:i for i,c in enumerate(CLASSES)}

DATA_ROOT = "test_data"   # 🔴 speaker-independent dataset

# =========================
# LLD FEATURE (STATISTICS)
# =========================
def extract_lld_stats(wav):
    y, sr = librosa.load(wav, sr=16000)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    lld = np.vstack([mfcc, delta, delta2])  # [39, T]
    return np.concatenate([lld.mean(axis=1), lld.std(axis=1)])  # [78]

# =========================
# CNN-1D EMBEDDER
# =========================
class CNN1D(nn.Module):
    def __init__(self, in_ch=39, num_classes=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)   # [B, C, T]
        x = self.encoder(x)
        x = x.squeeze(-1)
        return self.fc(x)


def cnn1d_embed(model, wav):
    y, sr = librosa.load(wav, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    lld = np.vstack([mfcc, delta, delta2]).T
    x = torch.tensor(lld, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).cpu().numpy().squeeze()

# =========================
# CNN-2D EMBEDDER
# =========================
class CNN2D(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.enc(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def cnn2d_embed(model, wav):
    y, sr = librosa.load(wav, sr=16000)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel = librosa.power_to_db(mel)
    x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).cpu().numpy().squeeze()

# =========================
# DATA LOADER (NO FOLDS)
# =========================
def collect_samples(split):
    X, y = [], []
    base = os.path.join(DATA_ROOT, split)
    for cls in CLASSES:
        cls_path = os.path.join(base, cls)
        if not os.path.exists(cls_path):
            continue
        for f in os.listdir(cls_path):
            if f.endswith(".wav"):
                X.append(os.path.join(cls_path, f))
                y.append(CLASS_TO_ID[cls])
    return X, np.array(y)

# =========================
# MAIN PIPELINE
# =========================
def main():
    cnn1d = CNN1D().to(DEVICE)
    cnn2d = CNN2D().to(DEVICE)

    cnn1d.load_state_dict(torch.load("models/cnn1d_final.pth", map_location=DEVICE))
    cnn2d.load_state_dict(torch.load("models/cnn2d_final.pth", map_location=DEVICE))

    cnn1d.eval()
    cnn2d.eval()

    def build_features(wavs):
        feats = []
        for w in wavs:
            f = np.concatenate([
                extract_lld_stats(w),
                cnn1d_embed(cnn1d, w),
                cnn2d_embed(cnn2d, w)
            ])
            feats.append(f)
        return np.array(feats)

    # ---------- Load data ----------
    X_tr_w, y_tr = collect_samples("Train")
    X_va_w, y_va = collect_samples("Validation")
    X_te_w, y_te = collect_samples("Test")

    X_tr = build_features(X_tr_w)
    X_va = build_features(X_va_w)
    X_te = build_features(X_te_w)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    X_te = scaler.transform(X_te)

    # ---------- Tune on Validation ----------
    best_f1, best_C = 0, None
    for C in [0.1, 1, 10]:
        clf = LogisticRegression(max_iter=1000, C=C)
        clf.fit(X_tr, y_tr)
        pred = clf.predict(X_va)
        f1 = f1_score(y_va, pred, average="macro")
        if f1 > best_f1:
            best_f1, best_C = f1, C

    # ---------- Final Train ----------
    clf = LogisticRegression(max_iter=1000, C=best_C)
    clf.fit(np.vstack([X_tr, X_va]), np.hstack([y_tr, y_va]))

    # ---------- Final Test ----------
    y_pred = clf.predict(X_te)

    print("\n===== FINAL SPEAKER-INDEPENDENT TEST RESULTS =====")
    print(classification_report(y_te, y_pred, target_names=CLASSES))
    print("Accuracy:", accuracy_score(y_te, y_pred))
    print("Macro F1:", f1_score(y_te, y_pred, average="macro"))
    print("Confusion Matrix:\n", confusion_matrix(y_te, y_pred))


if __name__ == "__main__":
    main()
