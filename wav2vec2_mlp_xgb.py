"""
=============================================================================
  Dysarthria Detection  —  Wav2Vec2 + Dual Classifier (MLP  &  XGBoost)
=============================================================================

  FULL ARCHITECTURE
  -----------------

  Raw Audio  (.wav, 16 kHz)
       |
       |  load_audio()  →  normalise amplitude  →  pad/trim to 3 sec
       ↓
  ┌─────────────────────────────────────────────────────────┐
  │            Wav2Vec2  Encoder  (FROZEN)                  │
  │  facebook/wav2vec2-base-960h  — 95 M parameters        │
  │                                                         │
  │  Step 1: CNN Feature Extractor  (7 conv layers)        │
  │          raw waveform  →  local acoustic features       │
  │                                                         │
  │  Step 2: Transformer Encoder  (12 layers, 768 hidden)   │
  │          contextual speech representations              │
  │                                                         │
  │  Step 3: Mean-pool over time  →  [768-dim embedding]   │
  └─────────────────────────────────────────────────────────┘
       |
       |   768-dim  Speech Embedding  (one vector per audio file)
       |
       ├────────────────────┬────────────────────┐
       ↓                    ↓                    ↓
  ┌──────────┐        ┌──────────┐         ┌──────────┐
  │   MLP    │        │ XGBoost  │         │ (future) │
  │Classifier│        │Classifier│         │   SVM    │
  └──────────┘        └──────────┘         └──────────┘
  768→256→64→2        n_estimators=300
  LayerNorm+ReLU      max_depth=4
  Dropout(0.4)        learning_rate=0.05
  AdamW + cosine      scale_pos_weight
       |                    |
       └─────────┬──────────┘
                 ↓
       Control  vs  Dysarthric

  TRAINING PROTOCOL
  -----------------
  - Per-utterance, per-fold  (10 utterances × 5 folds = 50 models each)
  - Wav2Vec2 is FROZEN → extract embeddings ONCE, reuse for all classifiers
  - MLP:    AdamW, cosine LR decay, early stopping (patience=12)
  - XGBoost: scale_pos_weight to handle class imbalance, early stopping
  - Results table per utterance type (Sentences / Words / Vowels)
  - Seed=42 for full reproducibility

=============================================================================
"""

import os
import random
import warnings
import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] xgboost not installed — pip install xgboost")

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
#  REPRODUCIBILITY
# ═══════════════════════════════════════════════════════════════
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

# ═══════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device : {DEVICE}")

DATA_ROOT = "data"
MODEL_ID  = "facebook/wav2vec2-base-960h"

UTTERANCE_GROUPS = {
    "Sentences" : ["S0", "S1"],
    "Words"     : ["PAPA", "PIPI", "PUPU"],
    "Vowels"    : ["A",  "E",  "I",  "O",  "U"],
}
ALL_WORDS = ["S0","S1","PAPA","PIPI","PUPU","A","E","I","O","U"]
FOLDS     = ["fold1","fold2","fold3","fold4","fold5"]
CLASSES   = ["Control","Dysarthric"]   # label 0 / 1

SR      = 16_000
MAX_LEN = SR * 3          # 3 seconds = 48,000 samples
EMB_DIM = 768             # wav2vec2-base hidden size

# ── MLP hyperparams ──────────────────────────────────────────
MLP_BATCH    = 16
MLP_EPOCHS   = 60
MLP_LR       = 3e-4
MLP_WD       = 1e-3
MLP_PATIENCE = 12
MLP_SMOOTH   = 0.05

# ── XGBoost hyperparams ──────────────────────────────────────
XGB_PARAMS = dict(
    n_estimators      = 300,
    max_depth         = 4,
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    use_label_encoder = False,
    eval_metric       = "logloss",
    random_state      = SEED,
    n_jobs            = -1,
)

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  LOAD WAV2VEC2  (loaded ONCE, shared across all experiments)
# ═══════════════════════════════════════════════════════════════
print(f"\nLoading {MODEL_ID} ...")
_processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
_encoder   = Wav2Vec2Model.from_pretrained(MODEL_ID).to(DEVICE)
_encoder.eval()

# Freeze all encoder weights
for p in _encoder.parameters():
    p.requires_grad = False

total_params    = sum(p.numel() for p in _encoder.parameters())
trainable_params = sum(p.numel() for p in _encoder.parameters() if p.requires_grad)
print(f"  Total encoder params    : {total_params:,}")
print(f"  Trainable encoder params: {trainable_params:,}  (all frozen — extract only)")


# ═══════════════════════════════════════════════════════════════
#  AUDIO  LOADING
# ═══════════════════════════════════════════════════════════════
def load_audio(path: str) -> np.ndarray:
    """
    Load a .wav file at 16 kHz mono.
    Normalise peak amplitude to ±1.
    Pad (with zeros) or trim to exactly MAX_LEN samples.
    Returns float32 numpy array of shape [MAX_LEN].
    """
    y, _ = librosa.load(path, sr=SR, mono=True)
    y    = librosa.util.normalize(y)
    if len(y) >= MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y, (0, MAX_LEN - len(y)))
    return y.astype(np.float32)


# ═══════════════════════════════════════════════════════════════
#  EMBEDDING EXTRACTION
# ═══════════════════════════════════════════════════════════════
def extract_embedding(audio_np: np.ndarray) -> torch.Tensor:
    """
    Raw audio [48000]
        ↓  Wav2Vec2 CNN feature extractor  (7 conv layers)
        ↓  Wav2Vec2 Transformer encoder    (12 layers, 768 dim)
    Hidden states  [1, T', 768]
        ↓  Mean-pool over T'  (temporal average pooling)
    Embedding  [768]

    Returns CPU float32 tensor of shape [768].
    """
    inputs = _processor(
        audio_np,
        sampling_rate = SR,
        return_tensors = "pt",
        padding        = True,
    )
    with torch.no_grad():
        hidden = _encoder(inputs.input_values.to(DEVICE)).last_hidden_state
        # hidden: [1, T', 768]  →  mean over T'  →  [768]
        emb = hidden.mean(dim=1).squeeze(0)

    return emb.cpu().float()


# ═══════════════════════════════════════════════════════════════
#  DATASET  —  pre-extract all embeddings at build time
# ═══════════════════════════════════════════════════════════════
class EmbeddingDataset(Dataset):
    """
    Collects all WAV files for one (word, fold, split).
    Extracts Wav2Vec2 embeddings at __init__ time (once, upfront).
    Since encoder is frozen, embeddings are static → safe to cache.
    No cross-fold leakage because each instance is scoped to one fold+split.
    """
    def __init__(self, root: str, word: str, fold: str, split: str):
        embeddings, labels = [], []

        for label, cls in enumerate(CLASSES):
            folder = os.path.join(root, word, fold, split, cls)
            if not os.path.exists(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                if not fname.lower().endswith(".wav"):
                    continue
                audio = load_audio(os.path.join(folder, fname))
                emb   = extract_embedding(audio)   # [768]
                embeddings.append(emb)
                labels.append(label)

        if embeddings:
            self.X = torch.stack(embeddings)                       # [N, 768]
            self.y = torch.tensor(labels, dtype=torch.long)        # [N]
        else:
            self.X = torch.zeros(0, EMB_DIM)
            self.y = torch.zeros(0, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    # Convenience: raw numpy arrays for sklearn / XGBoost
    def numpy(self):
        return self.X.numpy(), self.y.numpy()


def make_sampler(dataset: EmbeddingDataset):
    """WeightedRandomSampler to handle class imbalance."""
    labels = dataset.y.numpy()
    if len(set(labels)) < 2:
        return None
    counts  = np.bincount(labels)
    weights = 1.0 / counts
    sw      = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    return WeightedRandomSampler(sw, num_samples=len(sw), replacement=True)


# ═══════════════════════════════════════════════════════════════
#  MLP  CLASSIFIER
# ═══════════════════════════════════════════════════════════════
class MLPClassifier(nn.Module):
    """
    Speech Embedding  [B, 768]
         ↓  Linear(768 → 256)  +  LayerNorm  +  ReLU  +  Dropout(0.4)
         ↓  Linear(256 → 64)   +  LayerNorm  +  ReLU  +  Dropout(0.3)
         ↓  Linear(64  → 2)
    Logits  [B, 2]  →  softmax  →  [P(Control), P(Dysarthric)]

    Design choices:
      - LayerNorm (not BatchNorm): stable for small batches (10–30 samples/fold)
      - Two hidden layers: enough capacity for 768-dim embeddings, not overfit
      - Dropout 0.4 / 0.3: regularise heavily given small dataset
    """
    def __init__(self, input_dim: int = EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═══════════════════════════════════════════════════════════════
#  METRICS
# ═══════════════════════════════════════════════════════════════
def compute_metrics(y_true, y_pred, y_prob):
    """
    Returns (accuracy%, sensitivity%, specificity%, AUC).
    labels=[0,1] in confusion_matrix forces 2×2 even if
    model collapses to predicting one class.
    """
    acc = accuracy_score(y_true, y_pred) * 100
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sen = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    spe = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return acc, sen, spe, auc


# ═══════════════════════════════════════════════════════════════
#  MLP  TRAINING
# ═══════════════════════════════════════════════════════════════
def train_mlp(tr_ds, va_ds, te_ds):
    """
    Train MLP on pre-extracted embeddings.
    Returns (acc, sen, spe, auc) on test set.
    """
    sampler = make_sampler(tr_ds)
    tr_dl   = DataLoader(tr_ds, batch_size=MLP_BATCH,
                         sampler=sampler, drop_last=True)
    va_dl   = DataLoader(va_ds, batch_size=MLP_BATCH, shuffle=False)
    te_dl   = DataLoader(te_ds, batch_size=MLP_BATCH, shuffle=False)

    model  = MLPClassifier().to(DEVICE)
    optim_ = optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WD)

    def lr_fn(ep):
        warmup = 5
        if ep < warmup:
            return (ep + 1) / warmup
        prog = (ep - warmup) / max(MLP_EPOCHS - warmup, 1)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    sched   = optim.lr_scheduler.LambdaLR(optim_, lr_fn)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=MLP_SMOOTH)

    best_val, best_state, wait = 0.0, None, 0

    for epoch in range(MLP_EPOCHS):
        # ── train step ──────────────────────────────────
        model.train()
        for emb, lbl in tr_dl:
            emb, lbl = emb.to(DEVICE), lbl.to(DEVICE)
            optim_.zero_grad()
            loss = loss_fn(model(emb), lbl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim_.step()
        sched.step()

        # ── validation ──────────────────────────────────
        if len(va_ds) == 0:
            continue
        model.eval()
        vyt, vyp = [], []
        with torch.no_grad():
            for emb, lbl in va_dl:
                pred = model(emb.to(DEVICE)).argmax(1).cpu().numpy()
                vyp.extend(pred)
                vyt.extend(lbl.numpy())
        val_acc = accuracy_score(vyt, vyp)

        if val_acc > best_val:
            best_val   = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait       = 0
        else:
            wait += 1
            if wait >= MLP_PATIENCE:
                break

    # restore best weights
    if best_state:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # ── test ────────────────────────────────────────────
    model.eval()
    yt, yp, yprob = [], [], []
    with torch.no_grad():
        for emb, lbl in te_dl:
            out  = model(emb.to(DEVICE))
            prob = torch.softmax(out, 1)[:, 1].cpu().numpy()
            yp.extend(out.argmax(1).cpu().numpy())
            yprob.extend(prob)
            yt.extend(lbl.numpy())

    return compute_metrics(np.array(yt), np.array(yp), np.array(yprob))


# ═══════════════════════════════════════════════════════════════
#  XGBOOST  TRAINING
# ═══════════════════════════════════════════════════════════════
def train_xgboost(tr_ds, va_ds, te_ds):
    """
    Train XGBoost on pre-extracted embeddings (numpy arrays).
    Uses scale_pos_weight to handle class imbalance.
    Returns (acc, sen, spe, auc) on test set.

    XGBoost design choices:
      - n_estimators=300, learning_rate=0.05: slow learning, less overfit
      - max_depth=4: shallow trees → regularised for small data
      - subsample + colsample_bytree=0.8: stochastic boosting
      - scale_pos_weight: upweights minority class (like class_weight='balanced')
      - early_stopping_rounds=20: stops if val logloss doesn't improve
    """
    if not XGBOOST_AVAILABLE:
        return None

    X_tr, y_tr = tr_ds.numpy()
    X_va, y_va = va_ds.numpy()
    X_te, y_te = te_ds.numpy()

    if len(X_tr) == 0 or len(X_te) == 0:
        return None

    # Handle class imbalance
    counts = np.bincount(y_tr.astype(int))
    scale  = counts[0] / counts[1] if len(counts) > 1 and counts[1] > 0 else 1.0

    clf = xgb.XGBClassifier(
        **XGB_PARAMS,
        scale_pos_weight = scale,
        early_stopping_rounds = 20,
    )

    eval_set = [(X_va, y_va)] if len(X_va) > 0 else [(X_tr, y_tr)]
    clf.fit(X_tr, y_tr, eval_set=eval_set, verbose=False)

    y_pred  = clf.predict(X_te)
    y_prob  = clf.predict_proba(X_te)[:, 1]

    return compute_metrics(y_te, y_pred, y_prob)


# ═══════════════════════════════════════════════════════════════
#  TRAIN ONE FOLD  (shared embedding extraction for both classifiers)
# ═══════════════════════════════════════════════════════════════
def run_fold(word: str, fold: str):
    """
    1. Extract Wav2Vec2 embeddings for train/val/test  (done ONCE)
    2. Train MLP classifier   → metrics
    3. Train XGBoost classifier → metrics
    Returns dict with 'mlp' and 'xgb' keys.
    """
    print(f"      Extracting embeddings ...", end=" ", flush=True)
    tr_ds = EmbeddingDataset(DATA_ROOT, word, fold, "train")
    va_ds = EmbeddingDataset(DATA_ROOT, word, fold, "validation")
    te_ds = EmbeddingDataset(DATA_ROOT, word, fold, "test")
    print(f"train={len(tr_ds)}  val={len(va_ds)}  test={len(te_ds)}")

    if len(tr_ds) == 0 or len(te_ds) == 0:
        return None

    results = {}

    # ── MLP ─────────────────────────────────────────────
    print(f"      [MLP]     training ...", end=" ", flush=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    mlp_res = train_mlp(tr_ds, va_ds, te_ds)
    results["mlp"] = mlp_res
    acc, sen, spe, auc = mlp_res
    print(f"Acc={acc:.1f}%  Sen={sen:.1f}%  Spe={spe:.1f}%  AUC={auc:.3f}")

    # ── XGBoost ─────────────────────────────────────────
    if XGBOOST_AVAILABLE:
        print(f"      [XGBoost] training ...", end=" ", flush=True)
        np.random.seed(SEED)
        xgb_res = train_xgboost(tr_ds, va_ds, te_ds)
        results["xgb"] = xgb_res
        if xgb_res:
            acc, sen, spe, auc = xgb_res
            print(f"Acc={acc:.1f}%  Sen={sen:.1f}%  Spe={spe:.1f}%  AUC={auc:.3f}")
    else:
        results["xgb"] = None

    return results


# ═══════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════
all_results = {w: {"mlp": [], "xgb": []} for w in ALL_WORDS}

for word in ALL_WORDS:
    print(f"\n{'═'*60}  {word}  {'═'*60}")

    for fold in FOLDS:
        print(f"\n  ▶  {word} / {fold}")
        fold_res = run_fold(word, fold)
        if fold_res is None:
            print("     SKIPPED — no data")
            continue

        for clf_name in ("mlp", "xgb"):
            if fold_res.get(clf_name) is not None:
                all_results[word][clf_name].append(fold_res[clf_name])


# ═══════════════════════════════════════════════════════════════
#  RESULTS TABLES
# ═══════════════════════════════════════════════════════════════
SEP = "─" * 86

def print_table(clf_label: str, clf_key: str):
    print(f"\n\n{'═'*86}")
    print(f"  Wav2Vec2 (frozen 768-dim embedding)  +  {clf_label}")
    print(f"  Control vs Dysarthric  |  5-Fold Cross-Validation Mean")
    print(f"{'═'*86}")
    print(f"  {'Utterance Type':<16} {'Utterance':<10} "
          f"{'Accuracy(%)':<13} {'Sensitivity(%)':<16} {'Specificity(%)':<16} {'AUC'}")
    print(f"  {SEP}")

    overall_acc, overall_sen, overall_spe, overall_auc = [], [], [], []

    for group, words in UTTERANCE_GROUPS.items():
        first = True
        for word in words:
            data = all_results[word][clf_key]
            if not data:
                continue
            m_acc = np.mean([r[0] for r in data])
            m_sen = np.mean([r[1] for r in data])
            m_spe = np.mean([r[2] for r in data])
            m_auc = np.mean([r[3] for r in data])
            label = f"/{word}/" if group == "Vowels" else word
            utype = group if first else ""
            print(f"  {utype:<16} {label:<10} "
                  f"{m_acc:<13.1f} {m_sen:<16.1f} {m_spe:<16.1f} {m_auc:.3f}")
            overall_acc.append(m_acc); overall_sen.append(m_sen)
            overall_spe.append(m_spe); overall_auc.append(m_auc)
            first = False
        print(f"  {SEP}")

    if overall_acc:
        print(f"  {'OVERALL MEAN':<16} {'':<10} "
              f"{np.mean(overall_acc):<13.1f} {np.mean(overall_sen):<16.1f} "
              f"{np.mean(overall_spe):<16.1f} {np.mean(overall_auc):.3f}")
    print(f"{'═'*86}")


print_table("MLP Classifier  (768→256→64→2)", "mlp")

if XGBOOST_AVAILABLE:
    print_table("XGBoost Classifier  (n_est=300, depth=4)", "xgb")

print("\n\nDone.")
