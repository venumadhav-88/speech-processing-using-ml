import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, confusion_matrix
import time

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
NUM_CLASSES = 2

SR      = 16000
MAX_LEN = SR * 3


FRAME_LENGTHS_MS = [30, 45, 60, 75]
EPOCHS        = 25
PATIENCE      = 5
BATCH_SIZE    = 32
LR            = 5e-4
WEIGHT_DECAY  = 1e-4
LABEL_SMOOTHING = 0.1

# =========================
# AUDIO UTILS  (cache to RAM)
# =========================
_wav_cache = {}

def load_wav(path):
    if path in _wav_cache:
        return _wav_cache[path]
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = librosa.util.normalize(y)
    if len(y) > MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))
    _wav_cache[path] = y
    return y

# =========================
# DATASET
# =========================
class DysarthriaDataset(Dataset):
    def __init__(self, root, word, fold, split, frame_ms):
        self.frame_len = int(SR * frame_ms / 1000)
        self.hop_len   = self.frame_len // 2
        self.data      = []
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
        y      = load_wav(path)
        frames = librosa.util.frame(
            y, frame_length=self.frame_len, hop_length=self.hop_len
        ).T
        return torch.tensor(frames, dtype=torch.float32), label

def collate(batch):
    xs, ys = zip(*batch)
    max_t  = max(x.shape[0] for x in xs)
    padded = [nn.functional.pad(x, (0, 0, 0, max_t - x.shape[0])) for x in xs]
    return torch.stack(padded), torch.tensor(ys)

def make_sampler(dataset):
    labels  = [d[1] for d in dataset.data]
    counts  = np.bincount(labels)
    weights = 1.0 / counts
    sw      = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sw, len(sw))

# =========================
# MODEL
# =========================
class CNN1D_BiLSTM_Att(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),
        )
        self.lstm    = nn.LSTM(64, 128, num_layers=2, bidirectional=True,
                               batch_first=True, dropout=dropout)
        self.att     = nn.Linear(256, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(256, NUM_CLASSES)

    def forward(self, x):
        B, T, F = x.shape
        z = self.cnn(x.view(B * T, 1, F)).mean(-1).view(B, T, -1)
        z, _ = self.lstm(z)
        z = (z * torch.softmax(self.att(z), dim=1)).sum(1)
        return self.fc(self.dropout(z))

# =========================
# METRICS
# =========================
def metrics(yt, yp):
    cm  = confusion_matrix(yt, yp, labels=list(range(NUM_CLASSES)))
    acc = accuracy_score(yt, yp) * 100
    sen = np.mean([cm[i,i]/cm[i].sum() if cm[i].sum()>0 else 0 for i in range(NUM_CLASSES)]) * 100
    spe = np.mean([(cm.sum()-cm[i].sum()-cm[:,i].sum()+cm[i,i])/(cm.sum()-cm[i].sum())
                   if (cm.sum()-cm[i].sum())>0 else 0 for i in range(NUM_CLASSES)]) * 100
    return acc, sen, spe

# =========================
# TRAIN ONE FOLD
# =========================
def train_fold(word, fold, frame_ms):
    tr_ds = DysarthriaDataset(DATA_ROOT, word, fold, "train",      frame_ms)
    va_ds = DysarthriaDataset(DATA_ROOT, word, fold, "validation", frame_ms)
    te_ds = DysarthriaDataset(DATA_ROOT, word, fold, "test",       frame_ms)

    if len(tr_ds) == 0 or len(te_ds) == 0:
        return None

    tr = DataLoader(tr_ds, BATCH_SIZE, sampler=make_sampler(tr_ds), collate_fn=collate)
    va = DataLoader(va_ds, BATCH_SIZE, False, collate_fn=collate)
    te = DataLoader(te_ds, BATCH_SIZE, False, collate_fn=collate)

    model   = CNN1D_BiLSTM_Att().to(DEVICE)
    opt     = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_val, best_state, wait = 0.0, None, 0

    for ep in range(EPOCHS):
        model.train()
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # ── Early stopping on validation ──
        if len(va_ds) > 0:
            model.eval()
            vyt, vyp = [], []
            with torch.no_grad():
                for x, y in va:
                    vyp.extend(model(x.to(DEVICE)).argmax(1).cpu().numpy())
                    vyt.extend(y.numpy())
            val_acc = accuracy_score(vyt, vyp)
            if val_acc > best_val:
                best_val  = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break   # ← early stop

    if best_state:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for x, y in te:
            yp.extend(model(x.to(DEVICE)).argmax(1).cpu().numpy())
            yt.extend(y.numpy())

    return metrics(np.array(yt), np.array(yp))

# =========================
# MAIN LOOP
# =========================
final_results = {}
total_start   = time.time()

for word in ALL_WORDS:
    print(f"\n{'='*55}  {word}  {'='*55}")
    best_avg_acc, best_frame_ms, best_met = -1, None, None

    for frame_ms in FRAME_LENGTHS_MS:
        t0 = time.time()
        accs, sens, spes = [], [], []

        for fold in FOLDS:
            res = train_fold(word, fold, frame_ms)
            if res is None:
                continue
            a, se, sp = res
            accs.append(a); sens.append(se); spes.append(sp)
            print(f"  {word} | {frame_ms}ms | {fold} →  Acc={a:.1f}%  Sen={se:.1f}%  Spe={sp:.1f}%")

        if not accs:
            continue

        ma, mse, msp = np.mean(accs), np.mean(sens), np.mean(spes)
        elapsed = time.time() - t0
        print(f"  ▶ frame={frame_ms}ms  MeanAcc={ma:.1f}%  Sen={mse:.1f}%  Spe={msp:.1f}%  [{elapsed:.0f}s]")

        if ma > best_avg_acc:
            best_avg_acc  = ma
            best_frame_ms = frame_ms
            best_met      = (ma, msp, mse)

    if best_met:
        final_results[word] = (*best_met, best_frame_ms)
        print(f"  ★ BEST → frame={best_frame_ms}ms  Acc={best_met[0]:.1f}%")

total_elapsed = time.time() - total_start
print(f"\nTotal runtime: {total_elapsed/60:.1f} minutes")

# =========================
# TABLE OUTPUT
# =========================
SEP = "-" * 85
print(f"\n\n{'='*85}")
print("TABLE I. SPEECH CLASSIFICATION PERFORMANCE USING RAW SPEECH INPUT TO THE CNN.")
print("         OPTIMAL FRAME LENGTH FOR EACH UTTERANCE IS INDICATED IN THE LAST COLUMN.")
print(f"{'='*85}")
print(f"{'Utterance Type':<16} {'Utterance':<12} {'Accuracy (%)':<14} {'Specificity (%)':<17} {'Sensitivity (%)':<17} {'Optimal Frame (ms)'}")
print(SEP)

for group, words in UTTERANCE_GROUPS.items():
    first = True
    for word in words:
        if word not in final_results:
            continue
        acc, spe, sen, frm = final_results[word]
        label = f"/{word}/" if group == "Vowels" else word
        utype = group if first else ""
        print(f"{utype:<16} {label:<12} {acc:<14.0f} {spe:<17.0f} {sen:<17.0f} {frm}")
        first = False
    print(SEP)

all_accs = [final_results[w][0] for w in ALL_WORDS if w in final_results]
all_spes = [final_results[w][1] for w in ALL_WORDS if w in final_results]
all_sens = [final_results[w][2] for w in ALL_WORDS if w in final_results]
print(f"{'OVERALL MEAN':<16} {'':<12} {np.mean(all_accs):<14.0f} {np.mean(all_spes):<17.0f} {np.mean(all_sens):<17.0f}")
print(f"{'='*85}")