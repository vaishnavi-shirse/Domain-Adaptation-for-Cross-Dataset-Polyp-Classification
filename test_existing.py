import os, glob, csv, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

# ------------------------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------------------------
CHECKPOINT_PATH = "pso_coral_polyp_adapter.pth"
IMAGE_DIR = "labeled-images"   # Change to "data" if your images are inside data/
OUTPUT_CSV = "local_test_predictions.csv"

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE}")

# ------------------------------------------------------------------------------
# 2. MODEL ARCHITECTURE
# ------------------------------------------------------------------------------
class ResidualDANet(nn.Module):
    def __init__(self, in_dim=2048, bottleneck=256):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, bottleneck)
        self.adapter = nn.Sequential(
            nn.BatchNorm1d(bottleneck),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(bottleneck, bottleneck),
            nn.BatchNorm1d(bottleneck)
        )
        self.classifier = nn.Linear(bottleneck, 2)

    def forward(self, x):
        h = self.input_proj(x)
        z = torch.relu(h + 0.5 * self.adapter(h))
        return z, self.classifier(z)

backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
backbone.fc = nn.Identity()
backbone = backbone.to(DEVICE).eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ------------------------------------------------------------------------------
# 3. LOAD EXISTING IMAGES & EXTRACT FEATURES
# ------------------------------------------------------------------------------
valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
image_paths = sorted([
    p for p in glob.glob(os.path.join(IMAGE_DIR, "**", "*.*"), recursive=True)
    if p.lower().endswith(valid_exts)
])

if not image_paths:
    raise FileNotFoundError(f"No images found inside '{IMAGE_DIR}'. Check folder name (e.g. 'data' or 'labeled-images').")

print(f"Extracting ResNet-50 features for {len(image_paths)} images in '{IMAGE_DIR}'...")
CLASS_NAMES = ["normal", "polyp"]
feats, labels, true_names = [], [], []

with torch.inference_mode():
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        x = tf(img).unsqueeze(0).to(DEVICE)
        f = nn.functional.normalize(backbone(x).float(), p=2, dim=1)
        feats.append(f.cpu())

        parent = os.path.basename(os.path.dirname(path)).lower()
        t_label = "polyp" if "polyp" in parent else ("normal" if "normal" in parent else "unknown")
        true_names.append(t_label)
        labels.append(1 if t_label == "polyp" else (0 if t_label == "normal" else -1))

X_all = torch.cat(feats)
Y_all = torch.tensor(labels)

# ------------------------------------------------------------------------------
# 4. LOAD CHECKPOINT OR TRAIN LOCALLY IF .PTH IS NOT PRESENT
# ------------------------------------------------------------------------------
adapter = ResidualDANet().to(DEVICE)

if os.path.exists(CHECKPOINT_PATH):
    print(f"Loaded existing checkpoint: {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    adapter.load_state_dict(ckpt["model_state_dict"])
else:
    print(f"'{CHECKPOINT_PATH}' not found locally. Training ResidualDANet on existing labeled split...")
    labeled_mask = Y_all >= 0
    X_lab, Y_lab = X_all[labeled_mask], Y_all[labeled_mask]
    if len(X_lab) < 10:
        raise RuntimeError("Need at least 10 images in 'polyp' and 'normal' subfolders to train locally, or copy pso_coral_polyp_adapter.pth into this folder.")

    perm = torch.randperm(len(X_lab))
    split = int(0.8 * len(X_lab))
    train_idx, val_idx = perm[:split], perm[split:]

    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-4, weight_decay=1e-3)
    ce = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(X_lab[train_idx], Y_lab[train_idx]), batch_size=32, shuffle=True)

    adapter.train()
    for _ in range(30):
        for bx, by in loader:
            opt.zero_grad()
            _, logits = adapter(bx.to(DEVICE))
            loss = ce(logits, by.to(DEVICE))
            loss.backward()
            opt.step()

    torch.save({"model_state_dict": adapter.state_dict()}, CHECKPOINT_PATH)
    print(f"Saved newly trained local checkpoint to '{CHECKPOINT_PATH}'.")

# ------------------------------------------------------------------------------
# 5. RUN INFERENCE & SAVE PREDICTIONS
# ------------------------------------------------------------------------------
adapter.eval()
with torch.inference_mode():
    _, logits = adapter(X_all.to(DEVICE))
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    preds = torch.argmax(logits, dim=1).cpu().numpy()

results = []
for path, t_name, pred_idx, prob in zip(image_paths, true_names, preds, probs):
    results.append([path, t_name, CLASS_NAMES[int(pred_idx)], round(float(prob), 4)])

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "ground_truth", "predicted_class", "polyp_probability"])
    writer.writerows(results)

print(f"\nSaved {len(results)} predictions to '{OUTPUT_CSV}'.")
for row in results[:10]:
    print(f"  {os.path.basename(row[0])} -> Pred: {row[2]} (Polyp Prob: {row[3]:.2%}) | True: {row[1]}")

eval_mask = Y_all >= 0
if eval_mask.sum() > 0 and len(set(Y_all[eval_mask].tolist())) > 1:
    y_t = Y_all[eval_mask].numpy()
    y_p = preds[eval_mask.numpy()]
    y_pr = probs[eval_mask.numpy()]
    print("\n=== EVALUATION ON EXISTING DATA ===")
    print(f"Accuracy : {accuracy_score(y_t, y_p):.4f}")
    print(f"Macro-F1 : {f1_score(y_t, y_p, average='macro'):.4f}")
    print(f"AUROC    : {roc_auc_score(y_t, y_pr):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_t, y_p, target_names=CLASS_NAMES))