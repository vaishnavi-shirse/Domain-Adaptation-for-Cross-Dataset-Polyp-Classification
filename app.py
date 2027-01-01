from flask import Flask, jsonify, render_template, send_from_directory, request
import csv
from functools import lru_cache
import glob
import os
import random
import numpy as np

from common import prepare, coral_fast, fit_clf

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


@lru_cache(maxsize=1)
def load_inference_model():
    source_x = np.load(os.path.join(BASE_DIR, "feats", "kvasir_X.npy"))
    source_y = np.load(os.path.join(BASE_DIR, "feats", "kvasir_y.npy"))
    target_x = np.load(os.path.join(BASE_DIR, "feats", "polypgen_X.npy"))
    prepared = prepare(source_x, target_x)

    params_path = os.path.join(BASE_DIR, "best_params.csv")
    with open(params_path, newline="", encoding="utf-8") as handle:
        params = next(
            (row for row in csv.DictReader(handle)
             if row["method"] == "5_coral_PSO" and row["seed"] == "0"),
            None,
        )
    if params is None:
        raise RuntimeError("PSO inference parameters are unavailable.")

    classifier = fit_clf(
        coral_fast(prepared, 10 ** float(params["log_lambda"]),
                   float(params["alpha"])),
        source_y,
        float(params["log_C"]),
    )
    return prepared["scaler"], prepared["pca"], classifier


@lru_cache(maxsize=1)
def load_backbone():
    import torch
    import torch.nn as nn
    from torchvision import models

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    return backbone.to(device).eval(), device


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
        from torchvision import transforms

        backbone, device = load_backbone()

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        image = Image.open(destination).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            features = nn.functional.normalize(backbone(tensor).float(), p=2, dim=1)

        scaler, pca, classifier = load_inference_model()
        features = pca.transform(scaler.transform(features.cpu().numpy()))
        probability = classifier.predict_proba(features)[0, 1]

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
