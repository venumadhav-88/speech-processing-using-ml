import os
import random
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

# =========================
# FIX RANDOMNESS (CRITICAL)
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =========================
# IMPROVED CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "test_data"
FOLDS = ["a_fold1", "a_fold2", "a_fold3"]

CLASSES = ["Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SR = 16000
MAX_LEN = 4 * SR   # Increased to 4 seconds for more context
BATCH_SIZE = 16    # Larger batch for better gradient estimates
EPOCHS = 60
PATIENCE = 10
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

# =========================
# AUDIO UTILS WITH AUGMENTATION
# =========================
def load_wav(path):
    y, _ = librosa.load(path, sr=SR)
    y = librosa.util.normalize(y)
    if len(y) >= MAX_LEN:
        return y[:MAX_LEN]
    return np.pad(y, (0, MAX_LEN - len(y)))

def augment_audio(y):
    """Apply random augmentations"""
    # Time stretch (90%-110% speed)
    if random.random() > 0.5:
        rate = random.uniform(0.9, 1.1)
        y = librosa.effects.time_stretch(y, rate=rate)
    
    # Pitch shift (-2 to +2 semitones)
    if random.random() > 0.5:
        n_steps = random.uniform(-2, 2)
        y = librosa.effects.pitch_shift(y, sr=SR, n_steps=n_steps)
    
    # Add noise
    if random.random() > 0.5:
        noise = np.random.randn(len(y)) * 0.005
        y = y + noise
    
    # Normalize after augmentation
    y = librosa.util.normalize(y)
    
    # Pad/trim to MAX_LEN
    if len(y) >= MAX_LEN:
        return y[:MAX_LEN]
    return np.pad(y, (0, MAX_LEN - len(y)))

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(y):
    """Extract multiple audio features"""
    # Mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40)
    
    # Delta and delta-delta
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    # Combine features
    features = np.vstack([mel_db, mfcc, mfcc_delta, mfcc_delta2])
    return features

# =========================
# IMPROVED DATASET
# =========================
class AudioDataset(Dataset):
    def __init__(self, base, split, augment=False):
        self.samples = []
        self.augment = augment
        
        for cls in CLASSES:
            p = os.path.join(base, split, cls)
            if not os.path.exists(p):
                continue
            for f in os.listdir(p):
                if f.endswith(".wav"):
                    self.samples.append((os.path.join(p, f), CLASS_TO_ID[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav, label = self.samples[idx]
        
        if self.augment:
            y = librosa.load(wav, sr=SR)[0]
            y = librosa.util.normalize(y)
            y = augment_audio(y)
        else:
            y = load_wav(wav)
        
        # Extract features
        features = extract_features(y)
        
        return torch.tensor(features, dtype=torch.float32), label

# =========================
# IMPROVED MODEL: CNN + BiLSTM + ATTENTION
# =========================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        # x: [B, T, H]
        attn_weights = torch.softmax(self.attention(x), dim=1)  # [B, T, 1]
        attended = torch.sum(attn_weights * x, dim=1)  # [B, H]
        return attended

class ImprovedModel(nn.Module):
    def __init__(self, input_dim=248, num_classes=2):  # 128 mel + 40 mfcc + 40 delta + 40 delta2
        super().__init__()
        
        # Deeper CNN
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),
            
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),
            
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.MaxPool1d(2),
        )
        
        # Bidirectional LSTM with more layers
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        
        # Attention mechanism
        self.attention = AttentionLayer(256)
        
        # Classifier with dropout
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x: [B, F, T]
        x = self.cnn(x)  # [B, 256, T']
        x = x.permute(0, 2, 1)  # [B, T', 256]
        x, _ = self.lstm(x)  # [B, T', 256]
        x = self.attention(x)  # [B, 256]
        return self.classifier(x)

# =========================
# TRAIN + EVAL WITH IMPROVEMENTS
# =========================
def train_fold(fold):
    print(f"\n🔹 TRAINING {fold}")

    base = os.path.join(DATA_ROOT, fold)

    # Enable augmentation for training
    train_ds = AudioDataset(base, "Train", augment=True)
    val_ds   = AudioDataset(base, "Validation", augment=False)
    test_ds  = AudioDataset(base, "Test", augment=False)

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, BATCH_SIZE, num_workers=4)
    test_loader  = DataLoader(test_ds, BATCH_SIZE, num_workers=4)

    model = ImprovedModel().to(DEVICE)

    # Class-weighted loss with label smoothing
    labels = [y for _, y in train_ds.samples]
    counts = np.bincount(labels)
    weights = torch.tensor(1.0 / counts, dtype=torch.float32).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    # AdamW optimizer with weight decay
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=0.5, patience=5
    )

    best_f1 = 0
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            opt.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        preds, gold = [], []
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x.to(DEVICE))
                preds.extend(out.argmax(1).cpu().numpy())
                gold.extend(y.numpy())

        f1 = f1_score(gold, preds, average="macro")
        acc = accuracy_score(gold, preds)
        avg_loss = train_loss / len(train_loader)
        
        print(f"{fold} | Epoch {epoch:02d} | Loss {avg_loss:.4f} | Val Acc {acc:.3f} | Val F1 {f1:.3f}")

        # Update scheduler
        scheduler.step(f1)

        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("⏹ Early stopping")
                break

    # =========================
    # TEST
    # =========================
    model.load_state_dict(best_state)
    model.eval()

    preds, gold = [], []
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(DEVICE))
            preds.extend(out.argmax(1).cpu().numpy())
            gold.extend(y.numpy())

    print(f"\n{'='*50}")
    print(f"TEST RESULTS {fold}")
    print(f"{'='*50}")
    print(classification_report(gold, preds, target_names=CLASSES, digits=4))
    print(f"Accuracy: {accuracy_score(gold, preds):.4f}")
    print(f"Macro F1: {f1_score(gold, preds, average='macro'):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(gold, preds))
    
    return accuracy_score(gold, preds), f1_score(gold, preds, average='macro')

# =========================
# RUN ALL FOLDS
# =========================
if __name__ == "__main__":
    all_accs, all_f1s = [], []
    
    for fold in FOLDS:
        acc, f1 = train_fold(fold)
        all_accs.append(acc)
        all_f1s.append(f1)
    
    print(f"\n{'='*50}")
    print("OVERALL RESULTS")
    print(f"{'='*50}")
    print(f"Mean Accuracy: {np.mean(all_accs):.4f} ± {np.std(all_accs):.4f}")
    print(f"Mean Macro F1: {np.mean(all_f1s):.4f} ± {np.std(all_f1s):.4f}")