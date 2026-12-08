import os
import glob
import random
from tqdm import tqdm
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
import matplotlib.pyplot as plt

# ---------------------------
# PATHS
# ---------------------------
IMG_TRAIN_DIR = "path/to/bdd100k/images/10k/train"
IMG_VAL_DIR   = "path/to/bdd100k/images/10k/val"

MASK_TRAIN_DIR = "path/to/bdd100k/seg_maps/labels/train"
MASK_VAL_DIR   = "path/to/bdd100k/seg_maps/labels/val"

SAVE_DIR       = "./results_bisenet"
CHECKPOINT_DIR = "./models_bisenet"

# ---------------------------
# HYPERPARAMETERS
# ---------------------------
IMG_SIZE     = (640, 320)
BATCH_SIZE   = 4
LR           = 1e-3
EPOCHS       = 25
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
SEED         = 42
IGNORE_LABEL = 255


# ---------------------------
# LABEL MAP
# ---------------------------
def build_label_map(mask_dir, sample_limit=1000):
    files = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    if sample_limit:
        files = files[:sample_limit]
    uniq = set()
    print("Scanning masks for label IDs...")
    for p in tqdm(files):
        m = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        vals = np.unique(m).astype(int).tolist()
        uniq.update(vals)
    uniq = sorted(list(uniq))
    print("Unique IDs:", uniq)
    ids = [u for u in uniq if u != IGNORE_LABEL]
    id_to_idx = {orig: idx for idx, orig in enumerate(ids)}
    print("Mapped classes:", id_to_idx)
    return id_to_idx, ids


# ---------------------------
# DATASET
# ---------------------------
class BDDSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, id_to_idx, img_size=(640, 320), augment=False):
        self.augment   = augment
        self.id_to_idx = id_to_idx
        self.img_size  = img_size

        self.img_paths  = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        self.mask_paths = sorted(glob.glob(os.path.join(mask_dir, "*.png")))

        img_map = {}
        for p in self.img_paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            img_map[stem] = p

        mask_map = {}
        for p in self.mask_paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            if stem.endswith("_train_id"):
                stem = stem[:-len("_train_id")]
            mask_map[stem] = p

        common = sorted(set(img_map.keys()).intersection(mask_map.keys()))
        self.pairs = [(img_map[k], mask_map[k]) for k in common]
        print(f"Loaded {len(self.pairs)} pairs from {img_dir}")

        if augment:
            self.img_transform = T.Compose([
                T.ToPILImage(),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
            ])
        else:
            self.img_transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
            ])

    def remap_mask(self, mask):
        out = np.full_like(mask, IGNORE_LABEL, dtype=np.uint8)
        for orig, new in self.id_to_idx.items():
            out[mask == orig] = new
        return out

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_p, mask_p = self.pairs[idx]

        img = cv2.imread(img_p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_p, cv2.IMREAD_UNCHANGED)

        # Crop bottom 65% (remove top 35% sky/background)
        h, _ = img.shape[:2]
        crop_start = int(h * 0.35)
        img  = img[crop_start:]
        mask = mask[crop_start:]

        if self.augment and random.random() > 0.5:
            img  = np.fliplr(img).copy()
            mask = np.fliplr(mask).copy()

        img  = cv2.resize(img,  self.img_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
        mask = self.remap_mask(mask)

        img_t  = self.img_transform(img)
        mask_t = torch.from_numpy(mask.astype(np.int64))
        return img_t, mask_t


# ---------------------------
# METRICS
# ---------------------------
def per_class_iou(pred, target, n_classes, ignore_index=255):
    ious = []
    for cls in range(n_classes):
        pred_mask   = (pred == cls)
        target_mask = (target == cls)
        valid       = (target != ignore_index)
        inter = (pred_mask & target_mask & valid).sum()
        union = ((pred_mask | target_mask) & valid).sum()
        if union == 0:
