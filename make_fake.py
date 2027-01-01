import numpy as np, os
os.makedirs("feats", exist_ok=True)
rng = np.random.default_rng(0)
d = 64

def make(n, shift, scale):
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, d)) + y[:, None] * 1.5   # class signal
    X = X * scale + shift                              # "different camera"
    return X, y

Xs, ys = make(400, 0.0, 1.0)     # source domain
Xt, yt = make(400, 2.0, 1.6)     # target domain (shifted + stretched)

np.save("feats/fake_src_X.npy", Xs); np.save("feats/fake_src_y.npy", ys)
np.save("feats/fake_tgt_X.npy", Xt); np.save("feats/fake_tgt_y.npy", yt)
print("fake features saved")
