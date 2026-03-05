import numpy as np
import librosa

def extract_lld_sequence(wav_path, sr=16000, n_mfcc=13):
    y, sr = librosa.load(wav_path, sr=sr)
    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    T = mfcc.shape[1]

    if T < 3:
        delta = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)
    else:
        width = min(9, T if T % 2 == 1 else T - 1)
        width = max(width, 3)
        delta = librosa.feature.delta(mfcc, width=width)
        delta2 = librosa.feature.delta(mfcc, order=2, width=width)

    lld = np.vstack([mfcc, delta, delta2])   # [39, T]
    return lld.T                              # [T, 39]
