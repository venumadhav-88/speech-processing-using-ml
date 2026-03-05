import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

class CNN2DEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(base.children())[:-1])

    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)

def load_cnn2d_model(task):
    model = CNN2DEmbedder().to(DEVICE)
    state = torch.load(f"models/cnn2d_{task}.pth", map_location=DEVICE)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model

def extract_cnn2d_embedding(model, img_path):
    img = Image.open(img_path).convert("RGB")
    x = _transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return model(x).cpu().numpy().squeeze()
