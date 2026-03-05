import os
import numpy as np
import librosa
import torch
import torch.nn as nn
import joblib

from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "test_data"
FOLDS = ["a_fold1", "a_fold2"]
SR = 16000

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# =========================
# LLD FEATURES
# =========================
def extract_lld_stats(wav):
    y, sr = librosa.load(wav, sr=SR)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    T = mfcc.shape[1]

    if T < 3:
        delta = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)
    else:
        width = min(9, T if T % 2 == 1 else T - 1)
        width = max(width, 3)
        delta = librosa.feature.delta(mfcc, width=width)
        delta2 = librosa.feature.delta(mfcc, order=2, width=width)

    lld = np.vstack([mfcc, delta, delta2])
    return np.concatenate([lld.mean(axis=1), lld.std(axis=1)])  # [78]

# =========================
# CNN-1D ENCODER (2-CLASS)
# =========================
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
        self.fc = nn.Linear(128, 2)  # dummy head

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.encoder(x)
        return x.squeeze(-1)

def cnn1d_embed(model, wav):
    y, sr = librosa.load(wav, sr=SR)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    T = mfcc.shape[1]

    if T < 3:
        delta = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)
    else:
        width = min(9, T if T % 2 == 1 else T - 1)
        width = max(width, 3)
        delta = librosa.feature.delta(mfcc, width=width)
        delta2 = librosa.feature.delta(mfcc, order=2, width=width)

    lld = np.vstack([mfcc, delta, delta2]).T
    x = torch.tensor(lld, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        return model(x).cpu().numpy().squeeze()

# =========================
# CNN-2D ENCODER (2-CLASS)
# =========================
class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.encoder(x)
        return x.view(x.size(0), -1)

def cnn2d_embed(model, wav):
    y, sr = librosa.load(wav, sr=SR)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    mel = librosa.power_to_db(mel)

    x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).cpu().numpy().squeeze()

# =========================
# DATA COLLECTION
# =========================
def collect_all():
    X, y = [], []
    for fold in FOLDS:
        for split in ["Train", "Validation", "Test"]:
            base = os.path.join(DATA_ROOT, fold, split)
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
    print("🚀 FINAL FUSION — TRAINING ON ALL DATA")

    cnn1d = CNN1D().to(DEVICE)
    cnn2d = CNN2D().to(DEVICE)

    cnn1d.load_state_dict(torch.load("models/cnn1d_2class.pth", map_location=DEVICE), strict=False)
    cnn2d.load_state_dict(torch.load("models/cnn2d_2class.pth", map_location=DEVICE), strict=False)

    cnn1d.eval()
    cnn2d.eval()

    X_wavs, y = collect_all()
    print(f"Total samples: {len(y)}")

    feats = []
    for i, w in enumerate(X_wavs):
        f = np.concatenate([
            extract_lld_stats(w),
            normalize(cnn1d_embed(cnn1d, w).reshape(1, -1))[0],
            normalize(cnn2d_embed(cnn2d, w).reshape(1, -1))[0]
        ])
        feats.append(f)

        if (i + 1) % 25 == 0:
            print(f"Processed {i+1}/{len(X_wavs)}")

    X = np.array(feats)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    clf = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced"
    )
    clf.fit(X, y)

    # ===== METRICS ON FULL DATA =====
    y_pred = clf.predict(X)

    print("\n===== FINAL FUSION METRICS (FULL DATA) =====")
    print(classification_report(y, y_pred, target_names=CLASSES))
    print("Accuracy:", accuracy_score(y, y_pred))
    print("Macro F1:", f1_score(y, y_pred, average="macro"))
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "model": clf},
        "models/final_fusion_full.pkl"
    )
    print("\n✅ Model saved: models/final_fusion_full.pkl")

if __name__ == "__main__":
    main()