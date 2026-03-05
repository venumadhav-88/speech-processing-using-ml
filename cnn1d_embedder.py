import torch
import torch.nn as nn
from lld_features import extract_lld_sequence

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(39, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            #lld
            nn.Conv1d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.net(x)
        return x.squeeze(-1)

def load_cnn1d_model(task):
    model = CNN1D().to(DEVICE)
    model.load_state_dict(torch.load(f"models/cnn1d_{task}.pth", map_location=DEVICE))
    model.eval()
    return model

def extract_cnn1d_embedding(model, wav_path):
    lld = extract_lld_sequence(wav_path)
    x = torch.tensor(lld, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).cpu().numpy().squeeze()
