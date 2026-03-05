import os
import numpy as np
import pandas as pd
from glob import glob
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

DATA_ROOT = "data"   # root containing A, E, I, O, U, PAPA, PIPI, PUPU, S0, S1

UTTERANCE_GROUPS = {
    "Sentences": ["S0", "S1"],
    "Words":     ["PAPA", "PIPI", "PUPU"],
    "Vowels":    ["A", "E", "I", "O", "U"],
}
ALL_WORDS = ["S0", "S1", "PAPA", "PIPI", "PUPU", "A", "E", "I", "O", "U"]
FOLDS     = ["fold1", "fold2", "fold3", "fold4", "fold5"]
CLASSES   = ["Control", "Dysarthric"]

IMG_SIZE   = 224
BATCH_SIZE = 16
EPOCHS     = 15
LR         = 1e-4
PATIENCE   = 4        # early stopping

os.makedirs("../results", exist_ok=True)
os.makedirs("../models", exist_ok=True)

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],   # ImageNet mean/std for ResNet
                         [0.229, 0.224, 0.225]),
])

# =========================
# DATASET
# =========================
class SpectrogramDataset(Dataset):
    """
    Loads spectrogram PNGs from:
      data/<word>/<fold>/<split>/Control/*.png
      data/<word>/<fold>/<split>/Dysarthric/*.png
    """
    def __init__(self, root, word, fold, split, transform=None):
        self.data      = []
        self.transform = transform

        for label, cls in enumerate(CLASSES):
            p = os.path.join(root, word, fold, split, cls)
            if not os.path.exists(p):
                continue
            for f in os.listdir(p):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.data.append((os.path.join(p, f), label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label).long()

def make_sampler(dataset):
    labels  = [d[1] for d in dataset.data]
    counts  = np.bincount(labels)
    weights = 1.0 / counts
    sw      = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sw, len(sw))

# =========================
# METRICS
# =========================
def compute_metrics(y_true, y_pred, y_prob):
    cm  = confusion_matrix(y_true, y_pred)
    acc = (np.array(y_true) == np.array(y_pred)).mean() * 100

    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")

    return acc, sensitivity, specificity, auc, cm

# =========================
# TRAIN ONE FOLD
# =========================
def train_fold(word, fold):
    tr_ds = SpectrogramDataset(DATA_ROOT, word, fold, "train",      transform)
    va_ds = SpectrogramDataset(DATA_ROOT, word, fold, "validation", transform)
    te_ds = SpectrogramDataset(DATA_ROOT, word, fold, "test",       transform)

    if len(tr_ds) == 0 or len(te_ds) == 0:
        return None

    tr = DataLoader(tr_ds, BATCH_SIZE, sampler=make_sampler(tr_ds))
    va = DataLoader(va_ds, BATCH_SIZE, shuffle=False)
    te = DataLoader(te_ds, BATCH_SIZE, shuffle=False)

    # ResNet18 — same as original code
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc, best_state, wait = 0.0, None, 0

    for epoch in range(EPOCHS):
        # ── Train ──
        model.train()
        total_loss = 0
        for imgs, labels in tr:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # ── Validate + early stop ──
        if len(va_ds) > 0:
            model.eval()
            vyt, vyp = [], []
            with torch.no_grad():
                for imgs, labels in va:
                    vyp.extend(model(imgs.to(DEVICE)).argmax(1).cpu().numpy())
                    vyt.extend(labels.numpy())
            val_acc = (np.array(vyt) == np.array(vyp)).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break

    if best_state:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # ── Test ──
    model.eval()
    yt, yp, yprob = [], [], []
    with torch.no_grad():
        for imgs, labels in te:
            out  = model(imgs.to(DEVICE))
            prob = torch.softmax(out, dim=1)[:, 1]
            yprob.extend(prob.cpu().numpy())
            yp.extend(out.argmax(1).cpu().numpy())
            yt.extend(labels.numpy())

    return compute_metrics(np.array(yt), np.array(yp), np.array(yprob))

# =========================
# MAIN LOOP
# =========================
final_results = {}   # word -> (mean_acc, mean_sen, mean_spe, mean_auc)

for word in ALL_WORDS:
    print(f"\n{'='*55}  {word}  {'='*55}")
    accs, sens, spes, aucs = [], [], [], []

    for fold in FOLDS:
        print(f"  {word} | {fold} ...", end="  ", flush=True)
        res = train_fold(word, fold)
        if res is None:
            print("SKIPPED (no data)")
            continue
        acc, sen, spe, auc, cm = res
        accs.append(acc); sens.append(sen)
        spes.append(spe); aucs.append(auc)
        print(f"Acc={acc:.1f}%  Sen={sen:.1f}%  Spe={spe:.1f}%  AUC={auc:.3f}")

    if accs:
        final_results[word] = (
            np.mean(accs), np.mean(sens), np.mean(spes), np.mean(aucs)
        )
        print(f"  ★ MEAN → Acc={np.mean(accs):.1f}%  Sen={np.mean(sens):.1f}%  Spe={np.mean(spes):.1f}%  AUC={np.mean(aucs):.3f}")

# =========================
# SAVE MODEL (last word/fold as example)
# =========================
# torch.save(models.state_dict(), "models/resnet18_spectrogram.pth")
# print("\nModel saved → models/resnet18_spectrogram.pth")

# =========================
# TABLE OUTPUT
# =========================
SEP = "-" * 80
print(f"\n\n{'='*80}")
print("TABLE: ResNet18 CNN — Spectrogram Classification (Control vs Dysarthric)")
print(f"{'='*80}")
print(f"{'Utterance Type':<16} {'Utterance':<12} {'Accuracy(%)':<13} {'Sensitivity(%)':<16} {'Specificity(%)':<16} {'AUC'}")
print(SEP)

all_accs, all_sens, all_spes, all_aucs = [], [], [], []

for group, words in UTTERANCE_GROUPS.items():
    first = True
    for word in words:
        if word not in final_results:
            continue
        acc, sen, spe, auc = final_results[word]
        label = f"/{word}/" if group == "Vowels" else word
        utype = group if first else ""
        print(f"{utype:<16} {label:<12} {acc:<13.1f} {sen:<16.1f} {spe:<16.1f} {auc:.3f}")
        all_accs.append(acc); all_sens.append(sen)
        all_spes.append(spe); all_aucs.append(auc)
        first = False
    print(SEP)

print(f"{'OVERALL MEAN':<16} {'':<12} {np.mean(all_accs):<13.1f} {np.mean(all_sens):<16.1f} {np.mean(all_spes):<16.1f} {np.mean(all_aucs):.3f}")
print(f"{'='*80}")

# =========================
# OVERALL CONFUSION MATRIX (aggregate all folds/words)
# =========================
print("\nNote: Per-word confusion matrices available by storing cm per fold.")