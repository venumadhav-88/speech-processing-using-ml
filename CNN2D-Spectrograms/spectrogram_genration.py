"""
Converts all .wav files in the data/ folder to mel-spectrogram .png files.
Preserves the exact same folder structure:
  data/<word>/<fold>/<split>/Control/*.wav  →  spectrograms/<word>/<fold>/<split>/Control/*.png
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")   # MUST be before pyplot — this fixes 'module has no attribute axes'
import matplotlib.pyplot as plt
from tqdm import tqdm

# =========================
# CONFIG
# =========================
DATA_ROOT  = "data"
OUT_ROOT   = "spectrograms"
SR         = 16000
N_MELS     = 128
N_FFT      = 512
HOP_LENGTH = 256
MAX_LEN    = SR * 3   # 3 seconds

WORDS   = ["S0", "S1", "PAPA", "PIPI", "PUPU", "A", "E", "I", "O", "U"]
FOLDS   = ["fold1", "fold2", "fold3", "fold4", "fold5"]
SPLITS  = ["train", "validation", "test"]
CLASSES = ["Control", "Dysarthric"]

# =========================
# CONVERT ONE WAV -> PNG
# =========================
def wav_to_spectrogram(wav_path, out_path):
    try:
        y, _ = librosa.load(wav_path, sr=SR, mono=True)
        y    = librosa.util.normalize(y)

        if len(y) > MAX_LEN:
            y = y[:MAX_LEN]
        else:
            y = np.pad(y, (0, MAX_LEN - len(y)))

        mel    = librosa.feature.melspectrogram(
                     y=y, sr=SR, n_mels=N_MELS,
                     n_fft=N_FFT, hop_length=HOP_LENGTH)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        # --- plot with no axes / whitespace ---
        fig, ax = plt.subplots(figsize=(2.24, 2.24), dpi=100)
        ax.set_axis_off()
        librosa.display.specshow(
            mel_db, sr=SR, hop_length=HOP_LENGTH,
            x_axis=None, y_axis=None, ax=ax
        )
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        return True

    except Exception as e:
        print(f"\n  ERROR: {wav_path} -> {e}")
        return False

# =========================
# MAIN LOOP
# =========================
total, success, failed = 0, 0, 0

for word in WORDS:
    for fold in FOLDS:
        for split in SPLITS:
            for cls in CLASSES:
                in_dir  = os.path.join(DATA_ROOT, word, fold, split, cls)
                out_dir = os.path.join(OUT_ROOT,  word, fold, split, cls)

                if not os.path.exists(in_dir):
                    continue

                os.makedirs(out_dir, exist_ok=True)
                wav_files = [f for f in os.listdir(in_dir) if f.lower().endswith(".wav")]

                for f in tqdm(wav_files, desc=f"{word}/{fold}/{split}/{cls}", leave=False):
                    wav_path = os.path.join(in_dir, f)
                    out_path = os.path.join(out_dir, os.path.splitext(f)[0] + ".png")

                    if os.path.exists(out_path):   # skip already converted
                        success += 1; total += 1
                        continue

                    total += 1
                    if wav_to_spectrogram(wav_path, out_path):
                        success += 1
                    else:
                        failed += 1

print(f"\n{'='*50}")
print(f"Done!  Total={total}  Success={success}  Failed={failed}")
print(f"Spectrograms saved to: {OUT_ROOT}/")
print(f"{'='*50}")