"""Shared helpers: loading, the fixed target split, scoring, preprocessing,
fast CORAL, and the two optimisers (PSO and GA)."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


# ---------------------------------------------------------------- data
def load(name):
    return np.load(f"feats/{name}_X.npy"), np.load(f"feats/{name}_y.npy")


def split_target(yt, seed=0):
    """Fixed split of the target: 20% 'val' (optimiser may use it),
    80% 'test' (only for the final score). Same split everywhere."""
    idx = np.arange(len(yt))
    val_idx, test_idx = train_test_split(
        idx, train_size=0.2, stratify=yt, random_state=seed)
    return val_idx, test_idx


def evaluate(clf, X, y):
    pred = clf.predict(X)
    prob = clf.predict_proba(X)[:, 1]
    return dict(acc=accuracy_score(y, pred),
                f1=f1_score(y, pred),
                auc=roc_auc_score(y, prob))


def fit_clf(X, y, logC=0.0):
    return LogisticRegression(C=10 ** logC, max_iter=2000).fit(X, y)


# ---------------------------------------------------------- preprocessing
def prepare(Xs, Xt, n_comp=128):
    """Standardise (source stats) -> PCA (source+target, no labels) ->
    eigen-decompose both covariances ONCE."""
    sc = StandardScaler().fit(Xs)
    Xs, Xt = sc.transform(Xs), sc.transform(Xt)
    n_comp = min(n_comp, Xs.shape[1], len(Xs) + len(Xt) - 1)
    pca = PCA(n_comp, random_state=0).fit(np.vstack([Xs, Xt]))
    Xs, Xt = pca.transform(Xs), pca.transform(Xt)
    ws, Vs = np.linalg.eigh(np.cov(Xs, rowvar=False))
    wt, Vt = np.linalg.eigh(np.cov(Xt, rowvar=False))
    return dict(Xs=Xs, Xt=Xt,
                ws=np.clip(ws, 0, None), Vs=Vs,
                wt=np.clip(wt, 0, None), Vt=Vt,
                mu_s=Xs.mean(0), mu_t=Xt.mean(0))


def coral_fast(P, lam, alpha):
    """CORAL with strength alpha (0 = nothing, 1 = full) and ridge lam.
    Also moves the mean to the target's mean."""
    whiten = (P["Vs"] * (P["ws"] + lam) ** -0.5) @ P["Vs"].T
    recolor = (P["Vt"] * (P["wt"] + lam) ** 0.5) @ P["Vt"].T
    aligned = (P["Xs"] - P["mu_s"]) @ whiten @ recolor + P["mu_t"]
    return (1 - alpha) * P["Xs"] + alpha * aligned


def mean_var_target(P):
    """Simple baseline: re-scale the TARGET to have the source's mean/std."""
    Xs, Xt = P["Xs"], P["Xt"]
    sd_t = Xt.std(0) + 1e-8
    return (Xt - Xt.mean(0)) / sd_t * Xs.std(0) + Xs.mean(0)


# ------------------------------------------------------------ optimisers
def pso(fitness, bounds, seed=0, n_particles=15, iters=20,
        w=0.7, c1=1.5, c2=1.5, verbose=False):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds).T
    pos = rng.uniform(lo, hi, (n_particles, len(lo)))
    vel = np.zeros_like(pos)
    pbest = pos.copy()
    pbest_f = np.array([fitness(p) for p in pos])
    g = pbest[pbest_f.argmax()].copy()
    history = []
    for it in range(iters):
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos)
        pos = np.clip(pos + vel, lo, hi)
        f = np.array([fitness(p) for p in pos])
        better = f > pbest_f
        pbest[better], pbest_f[better] = pos[better], f[better]
        g = pbest[pbest_f.argmax()].copy()
        history.append(pbest_f.max())
        if verbose:
            print(f"  iter {it+1}: best fitness = {pbest_f.max():.4f}")
    return g, history


def ga(fitness, bounds, seed=0, pop=15, gens=20, mut=0.2, elite=2):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds).T
    P = rng.uniform(lo, hi, (pop, len(lo)))
    F = np.array([fitness(p) for p in P])
    history = []
    for _ in range(gens):
        order = np.argsort(-F)
        new = [P[i].copy() for i in order[:elite]]          # keep the best
        while len(new) < pop:
            # tournament selection of 2 parents
            a = max(rng.integers(0, pop, 3), key=lambda i: F[i])
            b = max(rng.integers(0, pop, 3), key=lambda i: F[i])
            r = rng.random(len(lo))
            child = r * P[a] + (1 - r) * P[b]                # blend crossover
            m = rng.random(len(lo)) < mut                    # mutation
            child = child + m * rng.normal(0, 0.1, len(lo)) * (hi - lo)
            new.append(np.clip(child, lo, hi))
        P = np.array(new)
        F = np.array([fitness(p) for p in P])
        history.append(F.max())
    return P[F.argmax()].copy(), history
