import os
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["No_Stroke", "Mild_Stroke", "Moderate_Stroke"]
CLASS_TO_ID = {c:i for i,c in enumerate(CLASSES)}

DATA_ROOT = "test_data"
FOLDS = ["a_fold1"]
EPOCHS = 20
BATCH_SIZE = 16

def mel_spec(wav):
    y, sr = librosa.load(wav, sr=16000)
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    return librosa.power_to_db(m)

class SpecDS(Dataset):
    def __init__(self, split):
        self.data=[]
        for fold in FOLDS:
            base=os.path.join(DATA_ROOT,fold,split)
            for cls in CLASSES:
                p=os.path.join(base,cls)
                if not os.path.exists(p): continue
                for f in os.listdir(p):
                    if f.endswith(".wav"):
                        self.data.append((os.path.join(p,f),CLASS_TO_ID[cls]))

    def __len__(self): return len(self.data)

    def __getitem__(self,i):
        w,y=self.data[i]
        x=mel_spec(w)
        return torch.tensor(x).unsqueeze(0), y

def pad2d(batch):
    xs,ys=zip(*batch)
    T=max(x.shape[-1] for x in xs)
    xs=[torch.nn.functional.pad(x,(0,T-x.shape[-1])) for x in xs]
    return torch.stack(xs), torch.tensor(ys)

class CNN2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.fc=nn.Linear(64,3)

    def forward(self,x):
        z=self.enc(x).view(x.size(0),-1)
        return self.fc(z), z

def train():
    tr=DataLoader(SpecDS("Train"),BATCH_SIZE,True,collate_fn=pad2d)
    va=DataLoader(SpecDS("Validation"),BATCH_SIZE,False,collate_fn=pad2d)

    m=CNN2D().to(DEVICE)
    opt=torch.optim.Adam(m.parameters(),1e-4)
    loss_fn=nn.CrossEntropyLoss()

    best=0
    for e in range(EPOCHS):
        m.train()
        for x,y in tr:
            x,y=x.to(DEVICE),y.to(DEVICE)
            opt.zero_grad()
            o,_=m(x)
            loss=loss_fn(o,y)
            loss.backward()
            opt.step()

        m.eval()
        ys,ps=[],[]
        with torch.no_grad():
            for x,y in va:
                x=x.to(DEVICE)
                o,_=m(x)
                ps+=o.argmax(1).cpu().tolist()
                ys+=y.tolist()

        f1=f1_score(ys,ps,average="macro")
        print(f"Epoch {e+1} | Val Macro-F1: {f1:.3f}")
        if f1>best:
            best=f1
            torch.save(m.state_dict(),"models/cnn2d_final.pth")

    print("✅ CNN-2D saved")

if __name__=="__main__":
    train()
