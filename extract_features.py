import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# Fast CPU inference settings
torch.set_num_threads(os.cpu_count() or 4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("features", exist_ok=True)
os.makedirs("feats", exist_ok=True)

# ResNet-18 runs ~4x faster on laptop CPUs while keeping strong endoscopic representations
weights = models.ResNet18_Weights.IMAGENET1K_V1
model = models.resnet18(weights=weights)
model.fc = nn.Identity()
model = model.to(device).eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

domains = ["kvasir", "sun", "piccolo", "polypgen"]

for name in domains:
    path = os.path.join("data", name)
    if not os.path.exists(path):
        continue

    ds = datasets.ImageFolder(path, transform=tf, allow_empty=True)
    if len(ds) == 0:
        print(f"Skipping {name} (0 images)")
        continue

    out_x = os.path.join("features", f"{name}_X.npy")
    out_y = os.path.join("features", f"{name}_y.npy")

    if os.path.exists(out_x) and os.path.exists(out_y):
        print(f"Skipping {name} (already extracted)")
        continue

    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
    X_list, y_list = [], []

    print(f"Extracting {name} ({len(ds)} images)...")
    with torch.inference_mode():
        for step, (imgs, labels) in enumerate(loader, 1):
            feats = model(imgs.to(device))
            feats = nn.functional.normalize(feats, p=2, dim=1)
            X_list.append(feats.cpu().numpy())
            y_list.append(labels.numpy())
            print(f"  Batch {step}/{len(loader)} done")

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    np.save(out_x, X)
    np.save(out_y, y)
    np.save(os.path.join("feats", f"{name}_X.npy"), X)
    np.save(os.path.join("feats", f"{name}_y.npy"), y)
    print(f"Saved {name}: X={X.shape}, y={y.shape}\n")