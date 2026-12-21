"""CORAL feature alignment whose 3 parameters are tuned by PSO (or GA)."""
import sys
import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from common import (load, split_target, evaluate, fit_clf, prepare,
                    coral_fast, pso, ga)

# alpha in [0,1], log10(lambda) in [-3,2], log10(C) in [-4,2]
BOUNDS = [(0, 1), (-3, 2), (-4, 2)]


def make_fitness(P, ys, yt, val_idx):
    """0.5*AUC + 0.5*balanced accuracy on the small labelled target-val part.
    (AUC alone is blind to threshold shifts; balanced acc handles imbalance.)"""
    Xt_val, yt_val = P["Xt"][val_idx], yt[val_idx]

    def fitness(p):
        alpha, loglam, logC = p
        clf = fit_clf(coral_fast(P, 10 ** loglam, alpha), ys, logC)
        prob = clf.predict_proba(Xt_val)[:, 1]
        return 0.5 * roc_auc_score(yt_val, prob) + \
               0.5 * balanced_accuracy_score(yt_val, prob > 0.5)
    return fitness


def optimize(P, ys, yt, val_idx, method="pso", seed=0, iters=20, pop=15):
    fit = make_fitness(P, ys, yt, val_idx)
    if method == "pso":
        return pso(fit, BOUNDS, seed=seed, n_particles=pop, iters=iters)
    return ga(fit, BOUNDS, seed=seed, pop=pop, gens=iters)


def experiment(src, tgt, method="pso", seed=0, iters=20):
    Xs, ys = load(src)
    Xt, yt = load(tgt)
    val_idx, test_idx = split_target(yt)
    P = prepare(Xs, Xt)
    best, hist = optimize(P, ys, yt, val_idx, method, seed, iters)
    alpha, loglam, logC = best
    clf = fit_clf(coral_fast(P, 10 ** loglam, alpha), ys, logC)
    res = evaluate(clf, P["Xt"][test_idx], yt[test_idx])
    print(f"{method.upper()} best (alpha, loglam, logC) = {np.round(best, 3)}")
    print("Adapted -> Acc %.3f  F1 %.3f  AUC %.3f" %
          (res["acc"], res["f1"], res["auc"]))
    return res, best, hist


if __name__ == "__main__":
    src, tgt = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("kvasir", "polypgen")
    experiment(src, tgt)