"""Learn how to combine Claude Opus 5.5 with our NLI classifier, by cross-validation on train only.

Opus ranks NOT_ACCURATE vs ACCURATE better than any single model (test AUC 0.764) but labels too few
citations NOT_ACCURATE. Instead of a hand-set rule, the decision is learned from the 2141 training
citations. Design fixed before the train predictions were read:

Features per citation: our classifier's out-of-fold log-probabilities (3; v5, the same 3 article
folds), Opus's three 0-100 scores / 100, and Opus's label one-hot (3).
Candidates:
  avg        equal-weight average of Opus's normalised scores and NLI probabilities (no fitting)
  avg+bias   avg with per-class log offsets tuned for macro-F1 on the training folds
  lr         multinomial logistic regression on the features (standardised, C = 1, unweighted)
  lr+bias    lr with per-class offsets tuned on inner out-of-fold predictions (2-fold inside the
             training folds), so the outer score is not optimistic
Selection: highest outer CV macro-F1, over the same article folds as every other result. The
winner is refitted on all train (offsets from its outer OOF predictions) and applied to test once.
Gate: it must beat our classifier's own CV macro-F1 on the same citations, or the report says so.
Citations quoted as examples in the prompt are left out of fitting and of CV scoring.

  python scripts/combine_frontier.py   # writes results/classification/frontier/combine.json
"""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / 'results' / 'classification' / 'frontier'
L = ['ACCURATE', 'NOT_ACCURATE', 'IRRELEVANT']
NLI = ['ACCURATE', 'NOT_ACCURATE', 'NOT ENOUGH INFO']
GRID = np.round(np.arange(-2, 2.01, 0.1), 2)


def read_jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def norm(label):
    return 'IRRELEVANT' if label == 'NOT ENOUGH INFO' else label


def mf1(g, p):
    return float(np.mean([2 * ((g == c) & (p == c)).sum() / max((g == c).sum() + (p == c).sum(), 1)
                          for c in range(3)]))


def tune_bias(logp, g):
    best, best_b = -1, (0.0, 0.0)
    for b1 in GRID:
        for b2 in GRID:
            s = mf1(g, (logp + np.array([0, b1, b2])).argmax(1))
            if s > best + 1e-12 or (abs(s - best) < 1e-12 and abs(b1) + abs(b2) < sum(map(abs, best_b))):
                best, best_b = s, (b1, b2)
    return np.array([0, *best_b])


def in_prompt(text, prompt):
    n = lambda s: re.sub(r'[^a-z0-9]+', ' ', re.sub(r'<\|[a-z_]+\|>', '', s.lower())).strip()
    w, t = n(text).split(), n(prompt)
    return any(' '.join(w[i:i + 12]) in t for i in range(max(1, len(w) - 11)))


def opus_features(rows, ids):
    S = np.array([[rows[i]['scores'][k] for k in L] for i in ids], float)
    lab = np.array([L.index(rows[i]['label']) for i in ids])
    return S, lab


def features(P_nli, S, lab):
    return np.hstack([np.log(P_nli + 1e-6), S / 100, np.eye(3)[lab]])


def avg_logp(P_nli, S):
    Po = S / np.maximum(S.sum(1, keepdims=True), 1)
    return np.log((Po + P_nli) / 2 + 1e-9)


def fit_lr(X, y):
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    return lambda Z: lr.predict_log_proba(sc.transform(Z))


def main():
    import sys
    sys.path.insert(0, str(ROOT / 'scripts'))
    from llm_frontier import INSTRUCTIONS, cases

    opus = {r['id']: r for r in read_jsonl(F / 'opus55_train.jsonl')}
    text = {c['id']: c['text'] for c in cases('train')}
    fold, nli = {}, {}
    for k in range(3):
        for r in read_jsonl(ROOT / f'results/classification/v5/cv_nli_f{k}/oof.jsonl'):
            fold[r['id']] = k
            nli[r['id']] = ([r['probs'][c] for c in NLI], norm(r['gold']))
    claim = {i: t.split('<context>\n', 1)[1].split('\n</context>', 1)[0] for i, t in text.items()}
    excluded = [i for i in claim if in_prompt(claim[i], INSTRUCTIONS)]
    missing = [i for i in nli if i not in opus or 'label' not in opus[i]]
    ids = sorted(i for i in nli if i not in excluded and i not in missing)
    g = np.array([L.index(nli[i][1]) for i in ids])
    P = np.array([nli[i][0] for i in ids])
    S, lab = opus_features(opus, ids)
    X = features(P, S, lab)
    fo = np.array([fold[i] for i in ids])
    A = avg_logp(P, S)

    oof = {name: np.zeros((len(ids), 3)) for name in ('avg', 'avg+bias', 'lr', 'lr+bias')}
    for k in range(3):
        tr, te = fo != k, fo == k
        oof['avg'][te] = A[te]
        oof['avg+bias'][te] = A[te] + tune_bias(A[tr], g[tr])
        model = fit_lr(X[tr], g[tr])
        oof['lr'][te] = model(X[te])
        # inner 2-fold over the two training folds for the offsets
        inner = np.zeros((tr.sum(), 3))
        ftr = fo[tr]
        for j in np.unique(ftr):
            a, b = ftr != j, ftr == j
            inner[b] = fit_lr(X[tr][a], g[tr][a])(X[tr][b])
        oof['lr+bias'][te] = model(X[te]) + tune_bias(inner, g[tr])

    res = {'n_cv': len(ids), 'excluded_in_prompt': excluded, 'missing_opus': len(missing),
           'nli_alone': {'accuracy': round(float((P.argmax(1) == g).mean()), 3), 'macro_f1': round(mf1(g, P.argmax(1)), 3)},
           'opus_alone': {'accuracy': round(float((lab == g).mean()), 3), 'macro_f1': round(mf1(g, lab), 3)},
           'cv': {}}
    for name, lp in oof.items():
        p = lp.argmax(1)
        res['cv'][name] = {'accuracy': round(float((p == g).mean()), 3), 'macro_f1': round(mf1(g, p), 3),
                           'per_fold': [round(mf1(g[fo == k], p[fo == k]), 3) for k in range(3)]}
    winner = max(res['cv'], key=lambda n: res['cv'][n]['macro_f1'])
    res['winner'] = winner
    res['gate_passed'] = res['cv'][winner]['macro_f1'] > res['nli_alone']['macro_f1']

    # refit the winner on all train, apply once to dev and test
    if winner.startswith('lr'):
        model = fit_lr(X, g)
    bias = tune_bias(oof['lr'] if winner == 'lr+bias' else A, g) if winner.endswith('bias') else np.zeros(3)
    res['final_bias'] = bias.tolist()
    from eval_frontier import metrics, mcnemar, bootstrap, nli_probs, auc
    for split in ('dev', 'test'):
        rows = {r['id']: r for r in read_jsonl(F / f'opus55_{split}.jsonl')}
        ann = {r['id']: r for r in read_jsonl(ROOT / f'results/annotations/{split}.jsonl')}
        nl = nli_probs(split)
        sid = sorted(rows)
        gs = np.array([L.index(norm(rows[i]['gold'])) for i in sid])
        Ps = np.array([nl[i] for i in sid])
        Ss, ls = opus_features(rows, sid)
        lp = (model(features(Ps, Ss, ls)) if winner.startswith('lr') else avg_logp(Ps, Ss)) + bias
        pred = lp.argmax(1)
        ours = Ps.argmax(1)
        art = np.array([ann[i]['reference'] for i in sid])
        prob = np.exp(lp)
        out = {'combined': metrics(gs, pred) | {'auc': auc(gs, prob[:, 1] - prob[:, 0])},
               'vs_ours': {'mcnemar': mcnemar(gs, pred, ours), 'bootstrap': bootstrap(gs, pred, ours),
                           'bootstrap_by_article': bootstrap(gs, pred, ours, art)}}
        if split == 'test':
            paper = {r['id']: L.index(norm(r['prediction']))
                     for r in read_jsonl(ROOT / 'results/classification/test/paper_20.jsonl')}
            pp = np.array([paper[i] for i in sid])
            out['vs_paper'] = {'mcnemar': mcnemar(gs, pred, pp), 'bootstrap': bootstrap(gs, pred, pp),
                               'bootstrap_by_article': bootstrap(gs, pred, pp, art)}
            fine = {}
            for labname in sorted({ann[i]['label'] for i in sid}):
                sel = np.array([ann[i]['label'] == labname for i in sid])
                fine[labname] = {'n': int(sel.sum()), 'combined': round(float((pred[sel] == gs[sel]).mean()), 3),
                                 'ours': round(float((ours[sel] == gs[sel]).mean()), 3)}
            out['by_fine_label'] = fine
        res[split] = out
    (F / 'combine.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('n_cv', 'nli_alone', 'opus_alone', 'cv', 'winner', 'gate_passed', 'final_bias')}, indent=1))
    for split in ('dev', 'test'):
        c = res[split]['combined']
        print(split, c['accuracy'], c['macro_f1'], c['f1'], 'flag', c['accurate_flagged'], 'auc', c['auc'])
        print(' vs ours', res[split]['vs_ours'])
    print(' vs paper', res['test']['vs_paper'])


if __name__ == '__main__':
    main()
