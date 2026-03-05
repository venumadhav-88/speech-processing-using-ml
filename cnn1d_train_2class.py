import os
import numpy as np
import librosa
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

DATA_ROOT = "data"

UTTERANCE_GROUPS = {
    "Sentences": ["S0", "S1"],
    "Words":     ["PAPA", "PIPI", "PUPU"],
    "Vowels":    ["A", "E", "I", "O", "U"],
}
ALL_WORDS = ["S0", "S1", "PAPA", "PIPI", "PUPU", "A", "E", "I", "O", "U"]
FOLDS     = ["fold1", "fold2", "fold3", "fold4", "fold5"]
CLASSES   = ["Control", "Dysarthric"]

# ── MFCC CONFIG ──────────────────────────────────────
SR         = 16000
MAX_LEN    = SR * 3       # 3 seconds
N_MFCC     = 13           # ← only 13 static coefficients, NO delta/delta-delta
N_FFT      = 512
HOP_LENGTH = 256
# Output shape: [13, T]  → CNN1D input: [B, 13, T]
# ─────────────────────────────────────────────────────

BATCH_SIZE     = 16
EPOCHS         = 40
LR             = 1e-3
WEIGHT_DECAY   = 1e-3
PATIENCE       = 8
LABEL_SMOOTHING = 0.05

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

# =========================
# MFCC EXTRACTION  (cached)
# =========================
_cache = {}

def extract_mfcc(path):
    """
    Returns [13, T] — 13 MFCC coefficients over T time frames.
    NO delta or delta-delta. Each coefficient normalised (zero mean, unit std).
    """
    if path in _cache:
        return _cache[path]

    y, _ = librosa.load(path, sr=SR, mono=True)
    y    = librosa.util.normalize(y)
    if len(y) > MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))

    # 13 MFCC coefficients only
    mfcc = librosa.feature.mfcc(
        y=y, sr=SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    ).astype(np.float32)   # [13, T]

    # Per-coefficient (row-wise) z-score normalisation
    mu  = mfcc.mean(axis=1, keepdims=True)
    std = mfcc.std(axis=1,  keepdims=True) + 1e-8
    mfcc = (mfcc - mu) / std              # [13, T]

    _cache[path] = mfcc
    return mfcc

# =========================
# AUGMENTATION
# =========================
def augment(feat):
    """Time and coefficient masking on [13, T]."""
    feat = feat.clone()
    C, T = feat.shape

    # Time masking: zero up to 20 frames
    t  = np.random.randint(0, min(20, T))
    t0 = np.random.randint(0, T - t + 1)
    feat[:, t0:t0+t] = 0

    # Coefficient masking: zero up to 4 MFCC rows
    f  = np.random.randint(0, min(4, C))
    f0 = np.random.randint(0, C - f + 1)
    feat[f0:f0+f, :] = 0

    return feat

# =========================
# DATASET
# =========================
class MFCCDataset(Dataset):
    def __init__(self, root, word, fold, split, augment_data=False):
        self.data    = []
        self.do_aug  = augment_data
        for label, cls in enumerate(CLASSES):
            p = os.path.join(root, word, fold, split, cls)
            if not os.path.exists(p):
                continue
            for f in os.listdir(p):
                if f.lower().endswith(".wav"):
                    self.data.append((os.path.join(p, f), label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        feat = torch.tensor(extract_mfcc(path))   # [13, T]
        if self.do_aug:
            feat = augment(feat)
        return feat, label

def collate(batch):
    xs, ys = zip(*batch)
    max_t  = max(x.shape[1] for x in xs)
    padded = [nn.functional.pad(x, (0, max_t - x.shape[1])) for x in xs]
    return torch.stack(padded), torch.tensor(ys)

def make_sampler(dataset):
    labels  = [d[1] for d in dataset.data]
    counts  = np.bincount(labels)
    weights = 1.0 / counts
    sw      = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sw, len(sw))

# =========================
# CNN1D MODEL  (13 input channels)
# =========================
class CNN1D_MFCC13(nn.Module):
    """
    Input: [B, 13, T]
      13 channels = 13 static MFCC coefficients
      T = time frames (~185 for 3-sec at HOP=256)

    Conv1d slides kernel along time axis (T),
    treating the 13 MFCC coefficients as channels.

    Block 1: 13  → 64,  kernel=5 → MaxPool(2) → [B, 64,  T/2]
    Block 2: 64  → 128, kernel=3 → MaxPool(2) → [B, 128, T/4]
    Block 3: 128 → 256, kernel=3 → MaxPool(2) → [B, 256, T/8]
    Global Average Pool → [B, 256]
    FC(256 → 128) → FC(128 → 2)

    Difference from 120-channel version:
    - Fewer input channels (13 vs 120)
    - Larger first kernel (5) to compensate for less input information
    - Same depth and classifier head
    """
    def __init__(self, dropout=0.4):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv1d(13, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),
        )

        self.block3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.3),
        )

        # Global Average Pooling — collapses T entirely → [B, 256]
        self.gap = nn.AdaptiveAvgPool1d(1)

        # GroupNorm(1,128) = LayerNorm equivalent — safe for batch_size=1
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GroupNorm(1, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.block1(x)   # [B, 64,  T/2]
        x = self.block2(x)   # [B, 128, T/4]
        x = self.block3(x)   # [B, 256, T/8]
        x = self.gap(x)      # [B, 256, 1]
        return self.classifier(x)

# =========================
# METRICS
# =========================
def compute_metrics(y_true, y_pred, y_prob):
    cm  = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred) * 100
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float("nan")
    return acc, sensitivity, specificity, auc

# =========================
# TRAIN ONE FOLD
# =========================
def train_fold(word, fold):
    tr_ds = MFCCDataset(DATA_ROOT, word, fold, "train",      augment_data=True)
    va_ds = MFCCDataset(DATA_ROOT, word, fold, "validation", augment_data=False)
    te_ds = MFCCDataset(DATA_ROOT, word, fold, "test",       augment_data=False)

    if len(tr_ds) == 0 or len(te_ds) == 0:
        return None

    tr = DataLoader(tr_ds, BATCH_SIZE, sampler=make_sampler(tr_ds),
                    collate_fn=collate, drop_last=True)
    va = DataLoader(va_ds, BATCH_SIZE, shuffle=False, collate_fn=collate)
    te = DataLoader(te_ds, BATCH_SIZE, shuffle=False, collate_fn=collate)

    model     = CNN1D_MFCC13().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    def lr_lambda(ep):
        warmup = 5
        if ep < warmup:
            return (ep + 1) / warmup
        progress = (ep - warmup) / max(EPOCHS - warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn   = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_val_acc, best_state, wait = 0.0, None, 0

    for epoch in range(EPOCHS):
        model.train()
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if len(va_ds) > 0:
            model.eval()
            vyt, vyp = [], []
            with torch.no_grad():
                for x, y in va:
                    vyp.extend(model(x.to(DEVICE)).argmax(1).cpu().numpy())
                    vyt.extend(y.numpy())
            val_acc = accuracy_score(vyt, vyp)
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

    model.eval()
    yt, yp, yprob = [], [], []
    with torch.no_grad():
        for x, y in te:
            out  = model(x.to(DEVICE))
            prob = torch.softmax(out, dim=1)[:, 1]
            yprob.extend(prob.cpu().numpy())
            yp.extend(out.argmax(1).cpu().numpy())
            yt.extend(y.numpy())

    return compute_metrics(np.array(yt), np.array(yp), np.array(yprob))

# =========================
# MAIN LOOP
# =========================
final_results = {}

for word in ALL_WORDS:
    print(f"\n{'='*55}  {word}  {'='*55}")
    accs, sens, spes, aucs = [], [], [], []

    for fold in FOLDS:
        print(f"  {word} | {fold} ...", end="  ", flush=True)
        res = train_fold(word, fold)
        if res is None:
            print("SKIPPED (no data)")
            continue
        acc, sen, spe, auc = res
        accs.append(acc); sens.append(sen)
        spes.append(spe); aucs.append(auc)
        print(f"Acc={acc:.1f}%  Sen={sen:.1f}%  Spe={spe:.1f}%  AUC={auc:.3f}")

    if accs:
        final_results[word] = (np.mean(accs), np.mean(sens), np.mean(spes), np.mean(aucs))
        print(f"  MEAN -> Acc={np.mean(accs):.1f}%  Sen={np.mean(sens):.1f}%  Spe={np.mean(spes):.1f}%  AUC={np.mean(aucs):.3f}")

# =========================
# TABLE OUTPUT
# =========================
SEP = "-" * 82
print(f"\n\n{'='*82}")
print("TABLE: CNN-1D + 13 MFCC (static only) — Control vs Dysarthric")
print(f"{'='*82}")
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
print(f"{'='*82}")