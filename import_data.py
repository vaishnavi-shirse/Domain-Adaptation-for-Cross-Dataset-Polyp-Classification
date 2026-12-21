import os, glob, shutil, random, subprocess

os.environ["KAGGLE_API_TOKEN"] = "YOUR_NEW_KAGGLE_API_TOKEN"  # Generate a fresh token at kaggle.com/settings

os.makedirs("raw/kvasir", exist_ok=True)
os.makedirs("raw/polypdb", exist_ok=True)

subprocess.run(["kaggle", "datasets", "download", "-d", "yasserhessein/the-kvasir-dataset", "-p", "raw/kvasir", "--unzip"], check=True)
subprocess.run(["kaggle", "datasets", "download", "-d", "debeshjha1/polypdb", "-p", "raw/polypdb", "--unzip"], check=True)

for split in ["Kvasir/train", "Kvasir/val", "PolypDB/train", "PolypDB/test"]:
    for cls in ["polyp", "normal"]:
        os.makedirs(f"data/{split}/{cls}", exist_ok=True)

random.seed(42)
kvasir_imgs = [p for p in glob.glob("raw/kvasir/**/*.*", recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png"))]
src_polyps = [p for p in kvasir_imgs if "polyps" in p.lower() and "dyed" not in p.lower()]
all_normals = [p for p in kvasir_imgs if any(k in p.lower() for k in ["normal-cecum", "normal-pylorus", "normal-z-line"])]
random.shuffle(all_normals)

src_normals = all_normals[:len(src_polyps)]
rem_normals = all_normals[len(src_polyps):]

for cls, imgs in [("polyp", src_polyps), ("normal", src_normals)]:
    random.shuffle(imgs)
    cut = int(0.8 * len(imgs))
    for p in imgs[:cut]: shutil.copy(p, f"data/Kvasir/train/{cls}/{os.path.basename(p)}")
    for p in imgs[cut:]: shutil.copy(p, f"data/Kvasir/val/{cls}/{os.path.basename(p)}")

tgt_polyps = [p for p in glob.glob("raw/polypdb/**/*.*", recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png")) and "mask" not in p.lower()]
n_bal = min(len(tgt_polyps), len(rem_normals))
random.shuffle(tgt_polyps)
tgt_polyps, tgt_normals = tgt_polyps[:n_bal], rem_normals[:n_bal]

for cls, imgs in [("polyp", tgt_polyps), ("normal", tgt_normals)]:
    random.shuffle(imgs)
    mid = len(imgs) // 2
    for p in imgs[:mid]: shutil.copy(p, f"data/PolypDB/train/{cls}/{os.path.basename(p)}")
    for p in imgs[mid:]: shutil.copy(p, f"data/PolypDB/test/{cls}/{os.path.basename(p)}")

print("Data successfully imported into ./data!")