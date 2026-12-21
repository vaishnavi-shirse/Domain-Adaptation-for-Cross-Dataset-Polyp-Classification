"""Task 2: source-only model, no adaptation. Scored on the SAME target test
split and in the SAME PCA space as the adapted model."""
import sys
from common import load, split_target, evaluate, fit_clf, prepare


def baseline(src, tgt):
    Xs, ys = load(src)
    Xt, yt = load(tgt)
    _, test_idx = split_target(yt)
    P = prepare(Xs, Xt)
    clf = fit_clf(P["Xs"], ys, logC=0.0)
    return evaluate(clf, P["Xt"][test_idx], yt[test_idx])


if __name__ == "__main__":
    if len(sys.argv) > 2:
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        pairs = [("kvasir", "polypgen"), ("kvasir", "sun"), ("sun", "piccolo")]
    for s, t in pairs:
        r = baseline(s, t)
        print(f"{s} -> {t}: Acc {r['acc']:.3f}  F1 {r['f1']:.3f}  AUC {r['auc']:.3f}")