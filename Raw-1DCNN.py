import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SR = 16000
DURATION = 3
MAX_LEN = SR * DURATION

BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4

FOLDS = ["a_fold1", "a_fold2","a_fold3"]

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

DATA_ROOT = "test_data"

# =========================
# UTILS
# =========================
def load_wav(path):
    y, _ = librosa.load(path, sr=SR)
    y = librosa.util.normalize(y)

    if len(y) < MAX_LEN:
        y = np.pad(y, (0, MAX_LEN - len(y)))
    else:
        y = y[:MAX_LEN]

    return y.astype(np.float32)

# =========================
# DATASET
# =========================
class RawAudioDataset(Dataset):
    def __init__(self, fold, split):
        self.samples = []

        base = os.path.join(DATA_ROOT, fold, split)
        for cls in CLASSES:
            cls_path = os.path.join(base, cls)
            if not os.path.exists(cls_path):
                continue
            for f in os.listdir(cls_path):
                if f.endswith(".wav"):
                    self.samples.append(
                        (os.path.join(cls_path, f), CLASS_TO_ID[cls])
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav, label = self.samples[idx]
        x = load_wav(wav)
        return torch.tensor(x), label

# =========================
# CNN-1D (RAW WAVEFORM)
# =========================
class CNN1D(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(64, 128, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):

        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.squeeze(-1)
        return self.fc(x)

# =========================
# CNN + LSTM (RAW WAVEFORM)
# =========================
class CNN_LSTM(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, 9, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),

            # variabe attarances handle
            #adding + + + multi layer connvections
            #activation function

            nn.Conv1d(32, 64, 9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4)
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)

        out, _ = self.lstm(x)
        out = out.mean(dim=1)

        return self.fc(out)

# =========================
# TRAIN / EVAL
# =========================
def train_fold(model, fold):
    print(f"\n🔹 TRAINING {fold}")

    train_ds = RawAudioDataset(fold, "Train")
    val_ds   = RawAudioDataset(fold, "Validation")
    test_ds  = RawAudioDataset(fold, "Test")

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds, BATCH_SIZE)
    test_loader  = DataLoader(test_ds, BATCH_SIZE)

    y_train = [y for _, y in train_ds.samples]
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    weights = torch.tensor(weights, dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_f1 = 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        model.eval()
        preds, gts = [], []

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                out = model(x).argmax(dim=1).cpu().numpy()
                preds.extend(out)
                gts.extend(y.numpy())

        f1 = f1_score(gts, preds, average="macro")
        print(f"{fold} | Epoch {epoch+1} | Loss {total_loss:.2f} | Val F1 {f1:.3f}")

        if f1 > best_f1:
            best_f1 = f1
            best_state = model.state_dict()

        if epoch > 5 and f1 < 0.20:
            print("⏹ Early stopping")
            break

    # Test
    model.load_state_dict(best_state)
    model.eval()

    preds, gts = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            out = model(x).argmax(dim=1).cpu().numpy()
            preds.extend(out)
            gts.extend(y.numpy())

    print(f"\n===== TEST RESULTS {fold} =====")
    print(classification_report(gts, preds, target_names=CLASSES))
    print("Accuracy:", accuracy_score(gts, preds))
    print("Macro F1:", f1_score(gts, preds, average="macro"))




# =========================
# RUN
# =========================
if __name__ == "__main__":
    for fold in FOLDS:
        #model = CNN_LSTM().to(DEVICE)   # change to CNN1D() if needed
        model = CNN1D().to(DEVICE)
        train_fold(model, fold)
