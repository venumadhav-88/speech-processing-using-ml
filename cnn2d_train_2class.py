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

SR         = 16000
MAX_LEN    = SR * 3
N_MFCC     = 40
N_FFT      = 512
HOP_LENGTH = 256

BATCH_SIZE     = 16
EPOCHS         = 40
LR             = 1e-3
WEIGHT_DECAY   = 1e-3
PATIENCE       = 8
LABEL_SMOOTHING = 0.05

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

# =========================
# MFCC EXTRACTION (cached)
# =========================
_cache = {}

def extract_mfcc(path):
    if path in _cache:
        return _cache[path]

    y, _ = librosa.load(path, sr=SR, mono=True)
    y    = librosa.util.normalize(y)
    if len(y) > MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))

    mfcc   = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                   n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    feat = np.stack([mfcc, delta, delta2], axis=0).astype(np.float32)

    for c in range(3):
        mu  = feat[c].mean()
        std = feat[c].std() + 1e-8
        feat[c] = (feat[c] - mu) / std

    _cache[path] = feat
    return feat

# =========================
# AUGMENTATION
# =========================
def augment(feat):
    feat = feat.clone()
    _, F, T = feat.shape
    f  = np.random.randint(0, min(8, F))
    f0 = np.random.randint(0, F - f + 1)
    feat[:, f0:f0+f, :] = 0
    t  = np.random.randint(0, min(20, T))
    t0 = np.random.randint(0, T - t + 1)
    feat[:, :, t0:t0+t] = 0
    return feat

# =========================
# DATASET
# =========================
class MFCCDataset(Dataset):
    def __init__(self, root, word, fold, split, augment_data=False):
        self.data   = []
        self.do_aug = augment_data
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
        feat = torch.tensor(extract_mfcc(path))
        if self.do_aug:
            feat = augment(feat)
        return feat, label

def collate(batch):
    xs, ys = zip(*batch)
    max_t  = max(x.shape[2] for x in xs)
    padded = [nn.functional.pad(x, (0, max_t - x.shape[2])) for x in xs]
    return torch.stack(padded), torch.tensor(ys)

def make_sampler(dataset):
    labels  = [d[1] for d in dataset.data]
    counts  = np.bincount(labels)
    weights = 1.0 / counts
    sw      = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sw, len(sw))

# =========================
# CNN2D MODEL  (fixed)
# =========================
class CNN2D_MFCC(nn.Module):
    """
    Input: [B, 3, 40, T]  — 3-channel MFCC image

    FIX 1: Only 2 MaxPool layers on freq axis (not 3)
            so 40-freq dim doesn't collapse to <1
    FIX 2: GroupNorm(1,64) in classifier instead of
            BatchNorm1d — works with batch_size=1

    Block1: 3->32,   MaxPool(2,2) -> [B, 32, 20, T/2]
    Block2: 32->64,  MaxPool(2,2) -> [B, 64, 10, T/4]
    Block3: 64->128, MaxPool(2,4) -> [B,128,  5, T/16]
    GAP -> [B, 128]
    FC(128->64) -> FC(64->2)
    """
    def __init__(self, dropout=0.4):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3,  32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64,  128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 4), stride=(2, 4)),
            nn.Dropout2d(0.3),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # GroupNorm(1, 64) = LayerNorm equivalent — safe for batch_size=1
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.GroupNorm(1, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.gap(x)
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

    tr = DataLoader(
        tr_ds, BATCH_SIZE,
        sampler=make_sampler(tr_ds),
        collate_fn=collate,
        drop_last=True        # FIX: drop last batch if size=1 to prevent BN crash
    )
    va = DataLoader(va_ds, BATCH_SIZE, shuffle=False, collate_fn=collate)
    te = DataLoader(te_ds, BATCH_SIZE, shuffle=False, collate_fn=collate)

    model     = CNN2D_MFCC().to(DEVICE)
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
        for imgs, labels in tr:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(imgs), labels).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if len(va_ds) > 0:
            model.eval()
            vyt, vyp = [], []
            with torch.no_grad():
                for imgs, labels in va:
                    vyp.extend(model(imgs.to(DEVICE)).argmax(1).cpu().numpy())
                    vyt.extend(labels.numpy())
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
print("TABLE: CNN-2D + MFCC (Delta + DeltaDelta) — Control vs Dysarthric")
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