import io
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

IMG = 128
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet statistics

class Prep(nn.Module):
    # grayscale [0,1] tensor (N,1,H,W) -> ImageNet-normalised 3-channel tensor
    def __init__(self):
        super().__init__()
        self.register_buffer("m", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor(STD).view(1, 3, 1, 1))
    def forward(self, x):
        return (x.repeat(1, 3, 1, 1) - self.m) / self.s

def make_head(in_ch, kind, drop=0.5, hidden=256):
    layers = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
    if kind == "linear":
        layers += [nn.Dropout(drop), nn.Linear(in_ch, 1)]
    else:
        layers += [nn.Linear(in_ch, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(drop),
                   nn.Linear(hidden, 64), nn.ReLU(inplace=True), nn.Dropout(drop / 2), nn.Linear(64, 1)]
    return nn.Sequential(*layers)

def split_backbone(name, pretrained=True):
    # returns (frozen_part, last_block, out_channels); frozen_part ends just before the last block
    w = "DEFAULT" if pretrained else None
    if name == "resnet18":
        m = torchvision.models.resnet18(weights=w)
        pre = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3)
        return pre, m.layer4, 512
    if name == "densenet121":
        f = torchvision.models.densenet121(weights=w).features
        pre = nn.Sequential(*list(f.children())[:10])            # conv0 ... transition3
        return pre, nn.Sequential(f.denseblock4, f.norm5, nn.ReLU(inplace=False)), 1024
    raise ValueError(name)

class FullModel(nn.Module):
    def __init__(self, pre, last, head):
        super().__init__()
        self.prep, self.pre, self.last, self.head = Prep(), pre, last, head
    def forward(self, x):
        with torch.no_grad():
            f = self.pre(self.prep(x))
        return self.head(self.last(f))

def build_full(arch, head_kind, drop=0.5, pretrained=True):
    pre, last, ch = split_backbone(arch, pretrained)
    return FullModel(pre, last, make_head(ch, head_kind, drop))

def load_gray(data):
    # bytes of a DICOM / PNG / JPEG file -> uint8 IMG x IMG grayscale array (same steps as training)
    try:
        import pydicom
        ds = pydicom.dcmread(io.BytesIO(data))
        a = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            a = a.max() - a
    except Exception:
        from PIL import Image
        a = np.array(Image.open(io.BytesIO(data)).convert("L")).astype(np.float32)
    lo, hi = a.min(), a.max()
    u8 = ((a - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    return cv2.resize(u8, (IMG, IMG), interpolation=cv2.INTER_AREA)

def predict_prob(model, img_u8):
    x = torch.from_numpy(img_u8.astype(np.float32) / 255.0)[None, None]
    model.eval()
    with torch.no_grad():
        return float(torch.sigmoid(model(x)).item())
