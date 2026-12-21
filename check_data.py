import os

for name in ["kvasir", "sun", "piccolo", "polypgen"]:
    for cls in ["non_polyp", "polyp"]:
        path = f"data/{name}/{cls}"
        n = len(os.listdir(path)) if os.path.isdir(path) else "MISSING"
        print(f"{name:10s} {cls:10s} {n}")