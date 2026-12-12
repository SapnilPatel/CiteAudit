"""Score the Claude Opus 5.5 baseline (llm_frontier.py) against our NLI classifier and the paper's system.

Everything here was fixed before the Opus predictions were read:
  - main label: the model's own "label" field;
  - secondary: the team's dev-fixed rule "IRRELEVANT if irrelevant_score >= 15" (llm_threeclass.py);
  - combination: equal-weight average of Opus's normalised scores and our 3-seed NLI probabilities,
    no weights fitted.
Paired tests: McNemar exact on accuracy; bootstrap (2000) over citations and over cited articles on macro-F1.

  python scripts/eval_frontier.py    # writes results/classification/frontier/report.json
"""
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / 'results' / 'classification' / 'frontier'
L = ['ACCURATE', 'NOT_ACCURATE', 'IRRELEVANT']
NLI_KEYS = ['ACCURATE', 'NOT_ACCURATE', 'NOT ENOUGH INFO']
RNG = np.random.default_rng(0)


def read_jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def norm(label):
    return 'IRRELEVANT' if label == 'NOT ENOUGH INFO' else label


def metrics(g, p):
    m = np.zeros((3, 3), int)
    for a, b in zip(g, p):
        m[a, b] += 1
    f1 = [2 * m[i, i] / max(m[i].sum() + m[:, i].sum(), 1) for i in range(3)]
    rec = [m[i, i] / max(m[i].sum(), 1) for i in range(3)]
    return {'accuracy': round(float(np.trace(m) / m.sum()), 3), 'macro_f1': round(float(np.mean(f1)), 3),
            'f1': dict(zip(L, [round(float(x), 3) for x in f1])),
            'recall': dict(zip(L, [round(float(x), 3) for x in rec])),
            'accurate_flagged': round(float(1 - rec[0]), 3), 'confusion': m.tolist()}


def mf1(g, p):
    return np.mean([2 * ((g == c) & (p == c)).sum() / max((g == c).sum() + (p == c).sum(), 1) for c in range(3)])


def auc(g, score):
    """NOT_ACCURATE vs ACCURATE ranking."""
    mask = (g == 0) | (g == 1)
    y, s = (g[mask] == 1), score[mask]
    pos, neg = s[y], s[~y]
    return round(float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
                       / (len(pos) * len(neg))), 3)


def mcnemar(g, a, b):
    only_a = int(((a == g) & (b != g)).sum()); only_b = int(((b == g) & (a != g)).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {'right_only_a': only_a, 'right_only_b': only_b, 'p': float(f'{p:.2g}')}


def bootstrap(g, a, b, groups=None, n=2000):
    d = []
    if groups is None:
        for _ in range(n):
            i = RNG.integers(0, len(g), len(g))
            d.append(mf1(g[i], a[i]) - mf1(g[i], b[i]))
    else:
        idx = {k: np.where(groups == k)[0] for k in np.unique(groups)}
        keys = list(idx)
        for _ in range(n):
            i = np.concatenate([idx[k] for k in RNG.choice(keys, len(keys))])
            d.append(mf1(g[i], a[i]) - mf1(g[i], b[i]))
    return {'delta_macro_f1': round(float(mf1(g, a) - mf1(g, b)), 3),
            'ci95': [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]}


def nli_probs(split):
    name = 'dev.jsonl' if split == 'dev' else 'ours_20r_test.jsonl'
    runs = [read_jsonl(ROOT / f'results/classification/v5/final_nli_s{s}/{name}') for s in range(3)]
    ids = [r['id'] for r in runs[0]]
    P = np.mean([[[r['probs'][k] for k in NLI_KEYS] for r in run] for run in runs], 0)
    return dict(zip(ids, P))


def evaluate(split):
    rows = {r['id']: r for r in read_jsonl(F / f'opus55_{split}.jsonl')}
    ann = {r['id']: r for r in read_jsonl(ROOT / f'results/annotations/{split}.jsonl')}
    nli = nli_probs(split)
    ids = sorted(rows)
    ok = [i for i in ids if 'label' in rows[i]]
    out = {'n': len(ids), 'failed': len(ids) - len(ok)}
    # citations Opus 5.5 refused were re-sent with server-side fallback (answered by Claude Opus 5)
    g = np.array([L.index(norm(rows[i]['gold'])) for i in ids])
    opus = np.array([L.index(rows[i]['label']) if 'label' in rows[i] else 0 for i in ids])
    S = np.array([[rows[i]['scores'][k] for k in L] if 'label' in rows[i] else [100, 0, 0] for i in ids], float)
    opus_thr = np.where(S[:, 2] >= 15, 2, opus)
    Pn = np.array([nli[i] for i in ids])
    ours = Pn.argmax(1)
    Po = S / np.maximum(S.sum(1, keepdims=True), 1)
    avg = (Po + Pn) / 2
    combo = avg.argmax(1)
    art = np.array([ann[i]['reference'] for i in ids])

    refused = np.array([bool(rows[i].get('refused_by_opus')) for i in ids])
    out['refused_by_opus'] = int(refused.sum())
    keep = ~refused
    out['opus_answered_subset'] = {'n': int(keep.sum()), 'opus': metrics(g[keep], opus[keep]),
                                   'ours': metrics(g[keep], ours[keep])}
    out['opus'] = metrics(g, opus) | {'auc': auc(g, Po[:, 1] - Po[:, 0])}
    out['opus_irr15'] = metrics(g, opus_thr)
    out['ours_nli_3seed'] = metrics(g, ours) | {'auc': auc(g, Pn[:, 1] - Pn[:, 0])}
    out['opus_plus_ours_avg'] = metrics(g, combo) | {'auc': auc(g, avg[:, 1] - avg[:, 0])}
    out['opus_vs_ours'] = {'mcnemar': mcnemar(g, opus, ours), 'bootstrap': bootstrap(g, opus, ours),
                           'bootstrap_by_article': bootstrap(g, opus, ours, art)}
    out['combo_vs_ours'] = {'mcnemar': mcnemar(g, combo, ours), 'bootstrap': bootstrap(g, combo, ours),
                            'bootstrap_by_article': bootstrap(g, combo, ours, art)}
    if split == 'test':
        paper = {r['id']: L.index(norm(r['prediction']))
                 for r in read_jsonl(ROOT / 'results/classification/test/paper_20.jsonl')}
        pp = np.array([paper[i] for i in ids])
        out['paper_reproduced'] = metrics(g, pp)
        out['opus_vs_paper'] = {'mcnemar': mcnemar(g, opus, pp), 'bootstrap': bootstrap(g, opus, pp),
                                'bootstrap_by_article': bootstrap(g, opus, pp, art)}
    # accuracy by fine-grained annotation label
    fine = {}
    for name, pred in (('opus', opus), ('ours', ours), ('combo', combo)):
        for lab in sorted({ann[i]['label'] for i in ids}):
            sel = np.array([ann[i]['label'] == lab for i in ids])
            fine.setdefault(lab, {'n': int(sel.sum())})[name] = round(float((pred[sel] == g[sel]).mean()), 3)
    out['by_fine_label'] = fine
    info = json.loads((F / f'batch_{split}.json').read_text())
    out['usage'] = info.get('usage'); out['approx_cost_usd'] = info.get('approx_cost_usd')
    return out


def main():
    report = {}
    for split in ('dev', 'test'):
        if (F / f'opus55_{split}.jsonl').exists():
            report[split] = evaluate(split)
    (F / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
