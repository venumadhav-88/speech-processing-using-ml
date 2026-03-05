import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
from PIL import Image

# =====================
# CONFIG
# =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = ["A","E","I","O","U","PAPA","PIPI","PUPU","S0","S1"]

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# =====================
# HANDCRAFTED FEATURES
# =====================
def extract_handcrafted(wav_path, sr=16000):
    y, sr = librosa.load(wav_path, sr=sr)
    y = librosa.util.normalize(y)

    feats = []

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats.extend(np.mean(mfcc, axis=1))
    feats.extend(np.std(mfcc, axis=1))

    feats.append(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    feats.append(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    feats.append(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    feats.append(np.mean(librosa.feature.zero_crossing_rate(y)))

    return np.array(feats, dtype=np.float32)

# =====================
# CNN-2D EMBEDDER
# =====================
class CNN2DEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.model = backbone

    def forward(self, x):
        return self.model(x)

def extract_cnn2d_embedding(model, png_path):
    img = Image.open(png_path).convert("RGB")
    img = IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(img).cpu().numpy().squeeze()
    return emb

# =====================
# CNN-1D EMBEDDER
# =====================
class CNN1D(nn.Module):
    def __init__(self, in_ch=39):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.net(x)
        return x.squeeze(-1)

def extract_lld_sequence(wav_path, sr=16000):
    y, sr = librosa.load(wav_path, sr=sr)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    if mfcc.shape[1] < 3:
        return None

    delta = librosa.feature.delta(mfcc, width=3)
    delta2 = librosa.feature.delta(mfcc, order=2, width=3)

    lld = np.vstack([mfcc, delta, delta2]).T
    return torch.tensor(lld, dtype=torch.float32)

def extract_cnn1d_embedding(model, wav_path):
    lld = extract_lld_sequence(wav_path)
    if lld is None:
        return None
    lld = lld.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(lld).cpu().numpy().squeeze()
    return emb

# =====================
# LOAD DATA
# =====================
def load_files(base_path):
    data = []
    for label, cls in [(0,"Control"), (1,"Dysarthric")]:
        cls_path = os.path.join(base_path, cls)
        if not os.path.exists(cls_path):
            continue
        for f in os.listdir(cls_path):
            if f.endswith(".wav"):
                data.append((os.path.join(cls_path,f), label))
    return data

# =====================
# FINAL FUSION TRAIN
# =====================
def train_final_fusion(task):
    print(f"\n🔹 FINAL FUSION → {task}")

    cnn2d = CNN2DEmbedder().to(DEVICE)
    cnn2d.load_state_dict(torch.load(f"models/cnn2d_{task}.pth", map_location=DEVICE), strict=False)
    cnn2d.eval()

    cnn1d = CNN1D().to(DEVICE)
    cnn1d.load_state_dict(torch.load(f"models/cnn1d_{task}.pth", map_location=DEVICE), strict=False)
    cnn1d.eval()

    X, y = [], []

    for fold in range(1,6):
        base = f"data/{task}/fold{fold}/train"
        spec_base = f"spectrograms/{task}/fold{fold}/train"

        for wav_path, label in load_files(base):
            png_path = wav_path.replace(base, spec_base).replace(".wav",".png")
            if not os.path.exists(png_path):
                continue

            try:
                h = extract_handcrafted(wav_path)
                c2 = extract_cnn2d_embedding(cnn2d, png_path)
                c1 = extract_cnn1d_embedding(cnn1d, wav_path)
                if c1 is None:
                    continue

                fused = np.hstack([h, c2, c1])
                X.append(fused)
                y.append(label)
            except:
                continue

    X = np.array(X)
    y = np.array(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )

    clf.fit(X, y)
    prob = clf.predict_proba(X)[:,1]
    pred = (prob > 0.5).astype(int)

    return {
        "Task": task,
        "Accuracy": accuracy_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC_AUC": roc_auc_score(y, prob)
    }

# =====================
# RUN ALL TASKS
# =====================
if __name__ == "__main__":
    results = []
    for task in TASKS:
        results.append(train_final_fusion(task))

    for r in results:
        print(r)
