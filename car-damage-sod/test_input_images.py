import os
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import os 
import shutil 
from PIL import Image

import torch 
import torch.nn as nn
from torch.nn import functional as F
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset

from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

import time
import psutil
import gc
import sys

# =========================
# CONFIG
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

YOLO_MODEL_PATH = "trained.pt"
U2NET_MODEL_PATH = "best_u2net.pth"

INPUT_DIR = "input_images"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 320  # for U2Net

# =========================
# LOAD YOLO (Ultralytics)
# =========================
from ultralytics import YOLO
yolo_model = YOLO(YOLO_MODEL_PATH)

# =========================
# LOAD U2NET
# =========================

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, dilation=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding= dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class RSU(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, depth=7):
        super().__init__()
        self.depth  = depth

        # input conv
        self.conv_in = ConvBNReLU(in_ch, out_ch)

        # encoder path
        self.enc = nn.ModuleList()
        self.pool= nn.ModuleList()
        for i in range(depth - 1):
            self.enc.append(ConvBNReLU(out_ch if i==0 else mid_ch, mid_ch))
            self.pool.append(nn.MaxPool2d(2, 2))

        # bottleneck (dilated conv — no pooling)
        self.bottleneck = ConvBNReLU(mid_ch, mid_ch, dilation=2)

        # decoder path
        self.dec = nn.ModuleList()
        for i in range(depth - 1):
            in_c = mid_ch * 2
            self.dec.append(ConvBNReLU(in_c, mid_ch if i < depth-2 else out_ch))

    def forward(self, x):
        x_in = self.conv_in(x)

        # encode
        enc_feats = []
        xe = x_in
        for i in range(self.depth - 1):
            xe = self.enc[i](xe)
            enc_feats.append(xe)
            xe = self.pool[i](xe)

        # bottleneck
        xd = self.bottleneck(xe)

        # decode
        for i in range(self.depth - 2, -1, -1):
            xd = F.interpolate(xd, size=enc_feats[i].shape[2:],
                               mode='bilinear', align_corners=False)
            xd = self.dec[self.depth - 2 - i](
                torch.cat([xd, enc_feats[i]], dim=1))
        # ✅ explicitly delete enc_feats after use
        del enc_feats

        return xd + x_in


class U2Net(nn.Module):
    def __init__(self):
        super().__init__()

        #encode stage
        self.enc1 = RSU(in_ch=3   ,mid_ch=16,  out_ch=64, depth=7)
        self.enc2 = RSU(in_ch=64  ,mid_ch=16,  out_ch=64, depth=6)
        self.enc3 = RSU(in_ch=64  ,mid_ch=16,  out_ch=64, depth=5)
        self.enc4 = RSU(in_ch=64  ,mid_ch=16,  out_ch=64, depth=4)
        self.enc5 = RSU(in_ch=64  ,mid_ch=16,  out_ch=64, depth=4)
        #bottleneck
        self.bottleneck = RSU(64, 16, 64, depth=4)
        # decode stage 
        self.dec5 = RSU(in_ch=128 ,mid_ch=16, out_ch=64, depth=4)
        self.dec4 = RSU(in_ch=128 ,mid_ch=16, out_ch=64, depth=4)
        self.dec3 = RSU(in_ch=128 ,mid_ch=16, out_ch=64, depth=5)
        self.dec2 = RSU(in_ch=128 ,mid_ch=16, out_ch=64, depth=6)
        self.dec1 = RSU(in_ch=128 ,mid_ch=16, out_ch=64, depth=7)

        # pooling 
        self.pool = nn.MaxPool2d(2,2)

        
        # side output heads (one per stage)
        self.side1 = nn.Conv2d(64,  1, 3, padding=1)
        self.side2 = nn.Conv2d(64,  1, 3, padding=1)
        self.side3 = nn.Conv2d(64, 1, 3, padding=1)
        self.side4 = nn.Conv2d(64, 1, 3, padding=1)
        self.side5 = nn.Conv2d(64, 1, 3, padding=1)
        self.side6 = nn.Conv2d(64, 1, 3, padding=1)



        # final fusion
        self.fuse = nn.Conv2d(6,1,1)
    def forward(self,x):
        H,W = x.shape[2:]
        # encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))

        # bottleneck
        bn = self.bottleneck(self.pool(e5))

        # decoder
        d5 = self.dec5(torch.cat([F.interpolate(bn, mode='bilinear', size=e5.shape[2:]
                                                ,align_corners=False),e5],dim=1))
        d4 = self.dec4(torch.cat([F.interpolate(d5,mode='bilinear', size=e4.shape[2:]
                                               ,align_corners=False),e4],dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4,mode='bilinear', size=e3.shape[2:]
                                               ,align_corners=False),e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3,mode='bilinear', size=e2.shape[2:]
                                               ,align_corners=False),e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2,mode='bilinear', size=e1.shape[2:]
                                               ,align_corners=False),e1], dim=1))
        # side outputs — all resized to input size
        
        s1 = F.interpolate(self.side1(d1), size=(H,W),
                           mode='bilinear', align_corners=False)
        s2 = F.interpolate(self.side2(d2), size=(H,W),
                           mode='bilinear', align_corners=False)
        s3 = F.interpolate(self.side3(d3), size=(H,W),
                           mode='bilinear', align_corners=False)
        s4 = F.interpolate(self.side4(d4), size=(H,W),
                           mode='bilinear', align_corners=False)
        s5 = F.interpolate(self.side5(d5), size=(H,W),
                           mode='bilinear', align_corners=False)
        s6 = F.interpolate(self.side6(bn), size=(H,W),
                           mode='bilinear', align_corners=False)

        # fuse all side outputs
        fused = self.fuse(torch.cat([s1,s2,s3,s4,s5,s6], dim=1))

        # return all outputs (for deep supervision loss)
        return fused, s1, s2, s3, s4, s5, s6
u2net = U2Net().to(DEVICE)
u2net.load_state_dict(torch.load(U2NET_MODEL_PATH, map_location=DEVICE, weights_only=True))
u2net.eval()

# =========================
# TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =========================
# HELPERS
# =========================
def predict_mask(crop):
    """Run U2Net on cropped image"""
    h, w = crop.shape[:2]

    pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    inp = transform(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = u2net(inp)
        pred = outputs[0]
        pred = torch.sigmoid(pred)

    mask = pred.squeeze().cpu().numpy()
    mask = cv2.resize(mask, (w, h))
    mask = (mask > 0.5).astype(np.uint8) * 255

    return mask


def overlay_mask(image, mask, color=(0, 255, 0)):
    """Overlay mask on image"""
    colored = np.zeros_like(image)
    colored[:, :] = color

    alpha = 0.5
    mask_bool = mask.astype(bool)

    image[mask_bool] = (
        image[mask_bool] * (1 - alpha) +
        colored[mask_bool] * alpha
    ).astype(np.uint8)

    return image


# =========================
# MAIN PIPELINE
# =========================
for img_name in os.listdir(INPUT_DIR):
    img_path = os.path.join(INPUT_DIR, img_name)

    image = cv2.imread(img_path)
    orig = image.copy()

    # --- YOLO detection ---
    results = yolo_model(image)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

        # crop ROI
        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # --- U2Net mask ---
        mask = predict_mask(crop)

        # --- paste mask back ---
        mask_full = np.zeros(orig.shape[:2], dtype=np.uint8)
        mask_full[y1:y2, x1:x2] = mask

        # --- overlay ---
        orig = overlay_mask(orig, mask_full)

        # draw bbox
        cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # save
    out_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(out_path, orig)

print("Done.")