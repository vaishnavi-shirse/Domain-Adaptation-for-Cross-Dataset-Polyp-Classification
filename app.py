from flask import Flask, jsonify, render_template, send_from_directory, request
import csv
import glob
import os
import random

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def read_results():
    rows = []
    path = os.path.join(BASE_DIR, "results.csv")
    if not os.path.exists(path):
        return rows
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics")
def metrics():
    rows = read_results()
    grouped = {}
    for row in rows:
        key = (row["method"],)
        grouped.setdefault(key, []).append(row)

    labels = {
        "1_source_only": "Source-only",
        "2_tuned_C_only": "Tuned C",
        "3_mean_var_match": "Mean/variance",
        "4_coral_default": "CORAL default",
        "5_coral_PSO": "CORAL + PSO",
        "6_coral_GA": "CORAL + GA",
        "7_target_only": "Target-only",
    }

    methods = []
    for method_key, label in labels.items():
        subset = [row for row in rows if row["method"] == method_key]
        if not subset:
            continue
        methods.append({
            "key": method_key,
            "name": label,
            "acc": round(sum(float(r["acc"]) for r in subset) / len(subset), 4),
            "f1": round(sum(float(r["f1"]) for r in subset) / len(subset), 4),
            "auc": round(sum(float(r["auc"]) for r in subset) / len(subset), 4),
        })
    return jsonify({"methods": methods, "experiments": len(rows)})


@app.route("/api/samples")
def samples():
    sample_rows = []
    for dataset, label in (("kvasir", "Polyp"), ("kvasir", "Normal"), ("polypgen", "Polyp")):
        folder = "polyp" if label == "Polyp" else "non_polyp"
        paths = glob.glob(os.path.join(DATA_DIR, dataset, folder, "*"))
        for path in random.sample(paths, min(3, len(paths))):
            sample_rows.append({
                "dataset": dataset.upper(),
                "label": label,
                "path": "/images/" + os.path.relpath(path, DATA_DIR).replace("\\", "/"),
                "name": os.path.basename(path),
            })
    random.shuffle(sample_rows)
    return jsonify(sample_rows)


@app.route("/images/<path:filename>")
def dataset_image(filename):
    return send_from_directory(DATA_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "No image selected"}), 400

    destination = os.path.join(UPLOAD_DIR, file.filename)
    file.save(destination)

    try:
        import torch
        import torch.nn as nn
        from PIL import Image
        from torchvision import models, transforms

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        backbone.fc = nn.Identity()
        backbone = backbone.to(device).eval()

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        image = Image.open(destination).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            features = nn.functional.normalize(backbone(tensor).float(), p=2, dim=1)

        checkpoint = os.path.join(BASE_DIR, "pso_coral_polyp_adapter.pth")
        if not os.path.exists(checkpoint):
            raise RuntimeError("The trained checkpoint is unavailable.")

        class ResidualDANet(nn.Module):
            def __init__(self, in_dim=2048, bottleneck=256):
                super().__init__()
                self.input_proj = nn.Linear(in_dim, bottleneck)
                self.adapter = nn.Sequential(
                    nn.BatchNorm1d(bottleneck),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(bottleneck, bottleneck),
                    nn.BatchNorm1d(bottleneck),
                )
                self.classifier = nn.Linear(bottleneck, 2)

            def forward(self, x):
                h = self.input_proj(x)
                z = torch.relu(h + 0.5 * self.adapter(h))
                return z, self.classifier(z)

        adapter = ResidualDANet().to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        adapter.load_state_dict(state["model_state_dict"])
        adapter.eval()

        with torch.inference_mode():
            _, logits = adapter(features)
            probability = torch.softmax(logits, dim=1)[0, 1].item()

        predicted = "Polyp" if probability >= 0.5 else "Normal"
        return jsonify({
            "prediction": predicted,
            "probability": round(probability, 4),
            "confidence": round(max(probability, 1 - probability), 4),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
