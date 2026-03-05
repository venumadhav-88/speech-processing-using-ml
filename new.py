import os
import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = "data"

TASKS = ["A","E","I","O","U","PAPA","PIPI","PUPU","S0","S1"]

FOLDS = ["fold1","fold2","fold3","fold4","fold5"]

CLASSES = ["Control","Dysarthric"]

CLASS_TO_ID = {
    "Control":0,
    "Dysarthric":1
}

SR = 16000
MAX_LEN = 3 * SR


# -------------------------
# LOAD WAV2VEC2
# -------------------------

print("Loading Wav2Vec2...")

processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-base-960h"
)

model = Wav2Vec2Model.from_pretrained(
    "facebook/wav2vec2-base-960h"
).to(DEVICE)

model.eval()


# -------------------------
# AUDIO PREPROCESS
# -------------------------

def load_audio(path):

    y,_ = librosa.load(path, sr=SR)

    y = librosa.util.normalize(y)

    if len(y) >= MAX_LEN:
        y = y[:MAX_LEN]
    else:
        y = np.pad(y,(0,MAX_LEN-len(y)))

    return y


# -------------------------
# EXTRACT EMBEDDING
# -------------------------

def extract_embedding(audio):

    inputs = processor(
        audio,
        sampling_rate=SR,
        return_tensors="pt",
        padding=True
    )

    input_values = inputs.input_values.to(DEVICE)

    with torch.no_grad():

        out = model(input_values)

        hidden = out.last_hidden_state

        emb = torch.mean(hidden,dim=1)

    return emb.cpu().numpy().squeeze()


# -------------------------
# COLLECT DATA
# -------------------------

def collect(split):

    X = []
    y = []

    for task in TASKS:

        for fold in FOLDS:

            base = os.path.join(DATA_ROOT,task,fold,split)

            for cls in CLASSES:

                path = os.path.join(base,cls)

                if not os.path.exists(path):
                    continue

                for f in os.listdir(path):

                    if f.endswith(".wav"):

                        X.append(os.path.join(path,f))
                        y.append(CLASS_TO_ID[cls])

    return X,np.array(y)


# -------------------------
# BUILD FEATURES
# -------------------------

def build_features(files):

    feats = []

    for i,f in enumerate(files):

        print("Processing",i+1,"/",len(files))

        audio = load_audio(f)

        emb = extract_embedding(audio)

        feats.append(emb)

    return np.array(feats)


# -------------------------
# MAIN
# -------------------------

def main():

    print("Collecting dataset...")

    Xtr_w,ytr = collect("train")
    Xva_w,yva = collect("validation")
    Xte_w,yte = collect("test")

    print("Extracting train embeddings...")
    Xtr = build_features(Xtr_w)

    print("Extracting validation embeddings...")
    Xva = build_features(Xva_w)

    print("Extracting test embeddings...")
    Xte = build_features(Xte_w)

    scaler = StandardScaler()

    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)
    Xte = scaler.transform(Xte)

    best_f1 = 0
    best_C = 1

    for C in [0.1,1,10]:

        clf = LogisticRegression(
            max_iter=2000,
            C=C,
            class_weight="balanced"
        )

        clf.fit(Xtr,ytr)

        pred = clf.predict(Xva)

        f1 = f1_score(yva,pred)

        if f1 > best_f1:
            best_f1 = f1
            best_C = C


    print("Best C:",best_C)

    clf = LogisticRegression(
        max_iter=2000,
        C=best_C,
        class_weight="balanced"
    )

    clf.fit(
        np.vstack([Xtr,Xva]),
        np.hstack([ytr,yva])
    )

    preds = clf.predict(Xte)

    print("\n===== FINAL RESULTS =====")

    print(
        classification_report(
            yte,
            preds,
            target_names=CLASSES
        )
    )

    print("Accuracy:",accuracy_score(yte,preds))

    print("F1:",f1_score(yte,preds))

    print("Confusion Matrix:\n",confusion_matrix(yte,preds))


if __name__ == "__main__":

    main()