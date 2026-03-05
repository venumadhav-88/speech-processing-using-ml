import numpy as np
import librosa

def extract_handcrafted(wav_path, sr=16000):
    y, sr = librosa.load(wav_path, sr=sr)
    y = librosa.util.normalize(y)

    feats = []

    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats.extend(np.mean(mfcc, axis=1))
    feats.extend(np.std(mfcc, axis=1))

    # Spectral features
    feats.append(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    feats.append(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    feats.append(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))

    # Zero Crossing Rate
    feats.append(np.mean(librosa.feature.zero_crossing_rate(y)))

    return np.array(feats)
