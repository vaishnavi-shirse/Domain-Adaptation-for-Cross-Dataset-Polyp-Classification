import os, shutil

ROOT = r"labeled-images\lower-gi-tract"
JOBS = {"polyps": r"data\kvasir\polyp",
        "cecum":  r"data\kvasir\non_polyp"}

for cur, dirs, files in os.walk(ROOT):
    name = os.path.basename(cur)
    if name in JOBS:
        dst = JOBS[name]
        os.makedirs(dst, exist_ok=True)
        n = 0
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                shutil.copy(os.path.join(cur, f), os.path.join(dst, f))
                n += 1
        print(f"{name:8s} -> {dst} : {n} images")