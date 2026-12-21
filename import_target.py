import os, sys, glob, shutil, random, subprocess

os.environ["KAGGLE_API_TOKEN"] = "YOUR_NEW_KAGGLE_API_TOKEN"  # Generate at kaggle.com/settings

os.makedirs("raw/polypdb", exist_ok=True)
kaggle_exe = os.path.join(os.path.dirname(sys.executable), "kaggle.exe")
subprocess.run([kaggle_exe, "datasets", "download", "-d", "debeshjha1/polypdb", "-p", "raw/polypdb", "--unzip"], check=True)
# Target folder expected by check_data.py (e.g., data/polypgen/polyp and data/polypgen/non_polyp)
target_domain = "polypgen"
os.makedirs(f"data/{target_domain}/polyp", exist_ok=True)
os.makedirs(f"data/{target_domain}/non_polyp", exist_ok=True)

# 1. Copy PolypDB polyp images
polyp_imgs = [
    p for p in glob.glob("raw/polypdb/**/*.*", recursive=True)
    if p.lower().endswith((".jpg", ".jpeg", ".png")) and "mask" not in p.lower()
]
random.seed(42)
random.shuffle(polyp_imgs)

# 2. Check if labeled-images/ has extra normal/non-polyp frames, or use a held-out split
extra_normals = [
    p for p in glob.glob("labeled-images/**/*.*", recursive=True)
    if p.lower().endswith((".jpg", ".jpeg", ".png")) and "normal" in p.lower()
]

n_copy = min(len(polyp_imgs), len(extra_normals)) if len(extra_normals) > 0 else min(len(polyp_imgs), 1000)

for p in polyp_imgs[:n_copy]:
    shutil.copy(p, f"data/{target_domain}/polyp/{os.path.basename(p)}")

for p in extra_normals[:n_copy]:
    shutil.copy(p, f"data/{target_domain}/non_polyp/{os.path.basename(p)}")

print(f"Populated data/{target_domain} -> polyp: {n_copy} | non_polyp: {min(n_copy, len(extra_normals))}")