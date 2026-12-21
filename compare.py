"""Task 4: all methods, same target test split, mean +- std over seeds.
Usage:
  python compare.py --fake                 # sanity test on fake data
  python compare.py                        # the 3 main pairs
  python compare.py --all --seeds 5        # all 12 ordered pairs
"""
import argparse, itertools
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import (load, split_target, evaluate, fit_clf, prepare,
                    coral_fast, mean_var_target)
from adapt_pso import optimize



DATASETS = ["kvasir", "polypgen"]
MAIN_PAIRS = [("kvasir", "polypgen")]

def run_pair(src, tgt, seeds, iters):
    Xs, ys = load(src)
    Xt, yt = load(tgt)
    val_idx, test_idx = split_target(yt)
    P = prepare(Xs, Xt)
    Xte, yte = P["Xt"][test_idx], yt[test_idx]
    rows, hists, params = [], [], []

    def add(method, seed, res):
        rows.append(dict(src=src, tgt=tgt, method=method, seed=seed, **res))

    # --- deterministic methods (computed once) ---
    add("1_source_only", 0, evaluate(fit_clf(P["Xs"], ys, 0), Xte, yte))

    best_c, best_auc = 0, -1                      # tune C only (alpha = 0)
    for logC in np.linspace(-2, 2, 9):
        c = fit_clf(P["Xs"], ys, logC)
        r = evaluate(c, P["Xt"][val_idx], yt[val_idx])
        a = 0.5 * r["auc"] + 0.5 * r["acc"]
        if a > best_auc:
            best_auc, best_c = a, logC
    add("2_tuned_C_only", 0, evaluate(fit_clf(P["Xs"], ys, best_c), Xte, yte))

    clf = fit_clf(P["Xs"], ys, 0)
    Xmv = mean_var_target(P)[test_idx]
    add("3_mean_var_match", 0, evaluate(clf, Xmv, yte))

    clf = fit_clf(coral_fast(P, 1.0, 1.0), ys, 0)
    add("4_coral_default", 0, evaluate(clf, Xte, yte))

    clf = fit_clf(P["Xt"][val_idx], yt[val_idx], 0)
    add("7_target_only", 0, evaluate(clf, Xte, yte))

    # --- optimised methods (one run per seed) ---
    for method, label in [("pso", "5_coral_PSO"), ("ga", "6_coral_GA")]:
        for seed in range(seeds):
            best, hist = optimize(P, ys, yt, val_idx, method, seed, iters)
            alpha, loglam, logC = best
            clf = fit_clf(coral_fast(P, 10 ** loglam, alpha), ys, logC)
            add(label, seed, evaluate(clf, Xte, yte))
            hists.append(dict(src=src, tgt=tgt, method=label, seed=seed, hist=hist))
            params.append(dict(src=src, tgt=tgt, method=label, seed=seed,
                               alpha=alpha, log_lambda=loglam, log_C=logC))
    print(f"done {src} -> {tgt}")
    return rows, hists, params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()

    if a.fake:
        pairs = [("fake_src", "fake_tgt")]
    elif a.all:
        pairs = list(itertools.permutations(DATASETS, 2))
    else:
        pairs = MAIN_PAIRS

    rows, hists, params = [], [], []
    for s, t in pairs:
        r, h, p = run_pair(s, t, a.seeds, a.iters)
        rows += r; hists += h; params += p

    df = pd.DataFrame(rows)
    df.to_csv("results.csv", index=False)
    pd.DataFrame(params).to_csv("best_params.csv", index=False)

    summ = (df.groupby(["src", "tgt", "method"])[["acc", "f1", "auc"]]
              .agg(["mean", "std"]).fillna(0).round(3))
    summ.to_csv("summary.csv")
    print("\n", summ.to_string())

    # ---- plot 1: PSO convergence ----
    plt.figure(figsize=(6, 4))
    for (s, t), g in pd.DataFrame(hists).query("method=='5_coral_PSO'").groupby(["src", "tgt"]):
        plt.plot(np.mean(np.vstack(g["hist"]), axis=0), label=f"{s}->{t}")
    plt.xlabel("iteration"); plt.ylabel("best validation fitness")
    plt.title("PSO convergence"); plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig("pso_convergence.png", dpi=150); plt.close()

    # ---- plot 2: AUC bars per pair ----
    m = df.groupby(["src", "tgt", "method"])["auc"].agg(["mean", "std"]).fillna(0).reset_index()
    m["pair"] = m["src"] + "->" + m["tgt"]
    methods = sorted(m["method"].unique())
    pl = list(m["pair"].unique())
    x = np.arange(len(pl)); wd = 0.8 / len(methods)
    plt.figure(figsize=(max(7, 1.6 * len(pl)), 4.5))
    for i, meth in enumerate(methods):
        d = m[m["method"] == meth].set_index("pair").loc[pl]
        plt.bar(x + i * wd, d["mean"], wd, yerr=d["std"], label=meth)
    plt.xticks(x + 0.4 - wd / 2, pl, rotation=30, ha="right")
    plt.ylabel("target-test AUC"); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig("auc_comparison.png", dpi=150); plt.close()
    print("saved results.csv, summary.csv, best_params.csv, plots")


if __name__ == "__main__":
    main()