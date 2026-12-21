"""EXPLORATORY (review response, 2026-12-21, not pre-registered): all numbers of results/review_response.md.

Definitions: README.md, "탐색 분석(리뷰 대응)", committed before this was run. Saved maps/scores only, no training and no
inference. Input: results/*.csv, <maps>/<category>/threshold.txt (copied into THRESHOLD_TXT below so that a fresh
clone can rebuild the report). This module computes; scripts/make_review_response.py writes the report and the figure.
"""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eval import baseline_table as bt
from eval import spotlight_zones as sz
from eval.metrics import auroc, threshold_at_recall
from eval.oracle_threshold import thresholds as oracle_thresholds

R = bt.ROOT / 'results'
CATS = bt.CATEGORIES
M7 = [c for c in CATS if c != 'vial']
M6 = [c for c in M7 if c != 'fruit_jelly']
SEED, SEED2, B, N_SPLIT, N_PERM = 20261208, 20261221, 2000, 200, 10000
GROUPS = {**{c: [c] for c in bt.SINGLE}, 'global_exposure': ['overexposed', 'underexposed'], 'spotlight': bt.SHIFTS}
KINDS = ['max', 'top0.1pct', 'top1pct']
CURVE = [round(0.80 + 0.01 * i, 2) for i in range(20)]
RULES = ['oracle_matched', 'oracle_budget']
KEY = ['category', 'label', 'scene', 'lighting']
# trained.threshold of superadd/models/<category>.json = threshold.txt next to the saved maps (train split only)
THRESHOLD_TXT = {'can': 0.792660653591156, 'fabric': 0.8700029850006104, 'fruit_jelly': 1.0532007217407227,
                 'rice': 0.8007440567016602, 'sheet_metal': 0.8236147165298462, 'vial': 0.7589139938354492,
                 'wallplugs': 0.9213604927062988, 'walnuts': 0.954761803150177}


def load():
    d = pd.read_csv(R / 'topk_image_scores.csv').merge(
        pd.read_csv(R / 'superadd_pixel_counts.csv')[KEY + ['tp', 'fp']], on=KEY, validate='one_to_one')
    assert len(d) == 1084
    d['post'] = (d.tp + d.fp > 0).astype(float)  # any pixel left in the post-processed binary map
    out = {}
    for c, g in d.groupby('category'):
        out[c] = {**{k: g[k].to_numpy(float) for k in KINDS + ['post']}, 'bad': (g.label == 'bad').to_numpy(),
                  'light': g.lighting.to_numpy(str), 'scene': g.scene.to_numpy(int)}
    return out


def rates(flag, bad, masks):
    """{group: (FPR, recall)}"""
    return {g: (flag[m & ~bad].mean(), flag[m & bad].mean()) for g, m in masks.items()}


def masks_of(light):
    return {g: m for g, ls in GROUPS.items() if (m := np.isin(light, ls)).any()}


def evaluate(d, idx, fixed_t, thr_px):
    """Every scalar of sections 1, 2 and 3a for one (re)sample, as {key: value}."""
    bad, light = d['bad'][idx], d['light'][idx]
    masks = masks_of(light)
    out = {}

    def put(tag, flag):
        for g, (f, r) in rates(flag, bad, masks).items():
            out[tag, g, 'fpr'], out[tag, g, 'recall'] = f, r

    for k in KINDS:
        s = d[k][idx]
        put(k, s >= threshold_at_recall(s[bad], 0.95))
        for g in ('regular', 'spotlight'):
            out[k, g, 'auroc'] = auroc(s[masks[g] & ~bad], s[masks[g] & bad])
    s = d['max'][idx]
    put('fixed', s >= fixed_t)
    put('px', s > thr_px)
    put('post', d['post'][idx] > 0)
    for r in CURVE:
        t = threshold_at_recall(s[bad], r)
        for g in ('regular', 'spotlight'):
            out[f'curve{r:.2f}', g, 'fpr'] = (s[masks[g] & ~bad] >= t).mean()
        out[f'curve{r:.2f}', 'all', 'recall'] = (s[bad] >= t).mean()
    return out


def stack(reps):
    return {k: np.array([r[k] for r in reps]) for k in reps[0]}


def split_folds(rng, d):
    """Boolean image mask of fold 0; scenes split at random within each label."""
    f = np.zeros(len(d['bad']), bool)
    for b in (False, True):
        sc = rng.permutation(np.unique(d['scene'][d['bad'] == b]))
        f |= (d['bad'] == b) & np.isin(d['scene'], sc[:math.ceil(len(sc) / 2)])
    return f


def crossfit(d, folds):
    """folds: two index arrays; threshold from the bad images of one, rates on the other, averaged over the swap."""
    s, bad, light = d['max'], d['bad'], d['light']
    parts = []
    for cal, ev in (folds, folds[::-1]):
        t = threshold_at_recall(s[cal][bad[cal]], 0.95)
        parts.append(rates(s[ev] >= t, bad[ev], masks_of(light[ev])))
    out = {}
    for g in parts[0]:
        for j, m in enumerate(('fpr', 'recall')):
            out['split', g, m] = np.mean([p[g][j] for p in parts])
    return out


def main_job(c, d):
    k = CATS.index(c)
    t = threshold_at_recall(d['max'][d['bad']], 0.95)
    n = np.arange(len(d['bad']))
    point = evaluate(d, n, t, THRESHOLD_TXT[c])
    cl = bt.scene_clusters(d['scene'], d['bad'])
    rng = np.random.default_rng([SEED, 1, k])  # same draws as eval/baseline_table.py (scene unit)
    boot = stack([evaluate(d, bt.scene_resample(rng, cl), t, THRESHOLD_TXT[c]) for _ in range(B)])
    rng = np.random.default_rng([SEED2, 1, k])
    b2 = []
    for _ in range(B):
        i = bt.scene_resample(rng, cl)
        s, bad = d['max'][i], d['bad'][i]
        b2.append({('seed2', g, 'fpr'): v[0] for g, v in
                   rates(s >= threshold_at_recall(s[bad], 0.95), bad, masks_of(d['light'][i])).items()})
    boot.update(stack(b2))
    point.update({('seed2', g, 'fpr'): point['max', g, 'fpr'] for g in masks_of(d['light'])})
    # 3b
    f = split_folds(np.random.default_rng([SEED, 31, k]), d)
    point.update(crossfit(d, (n[f], n[~f])))
    rng = np.random.default_rng([SEED, 33, k])
    cls = [bt.scene_clusters(np.where(m, d['scene'], -1), d['bad']) for m in (f, ~f)]
    cls = [[[x for x in per if d['scene'][x[0]] >= 0 and m[x[0]]] for per in cc] for cc, m in zip(cls, (f, ~f))]
    boot.update(stack([crossfit(d, tuple(bt.scene_resample(rng, cc) for cc in cls)) for _ in range(B)]))
    rng = np.random.default_rng([SEED, 32, k])
    many = []
    for _ in range(N_SPLIT):
        f = split_folds(rng, d)
        many.append(crossfit(d, (n[f], n[~f])))
    ties = {'threshold': t, 'n_bad': int(d['bad'].sum()), 'k': math.ceil(0.95 * d['bad'].sum() - 1e-9),
            'at_threshold': int((d['max'][d['bad']] == t).sum()), 'detected': int((d['max'][d['bad']] >= t).sum()),
            'n': {g: (int((m & ~d['bad']).sum()), int((m & d['bad']).sum())) for g, m in masks_of(d['light']).items()}}
    return point, boot, stack(many), ties


def perm_job(c, d, mode, n_perm):
    """Oracle gains (rule - baseline FPR on good spotlight images). Returns observed {rule: gain} and
    null arrays {(rule, 'pseudo'|'true'): (n_perm,)}."""
    s, bad, light = d['max'], d['bad'], d['light']
    t0 = threshold_at_recall(s[bad], 0.95)
    true_sp = np.isin(light, bt.SHIFTS) & ~bad
    if mode == 'scene':
        blocks = [np.flatnonzero((bad == b) & (d['scene'] == q)) for b in (False, True) for q in np.unique(d['scene'][bad == b])]
    else:
        blocks = [np.flatnonzero(bad == b) for b in (False, True)]

    def gains(lab):
        ps = np.isin(lab, bt.SHIFTS) & ~bad
        out = {}
        for r in RULES:
            flag = s >= oracle_thresholds(r, s, bad, lab)
            for name, m in (('pseudo', ps), ('true', true_sp)):
                out[r, name] = flag[m].mean() - (s[m] >= t0).mean()
        return out

    rng = np.random.default_rng([SEED, 41 if mode == 'scene' else 42, CATS.index(c)])
    null = []
    for _ in range(n_perm):
        lab = light.copy()
        for i in blocks:
            lab[i] = light[rng.permutation(i)]
        null.append(gains(lab))
    return gains(light), stack(null)


def calibration_job(c, d, outer, inner):
    """Is evaluation (ii) a calibrated test? Shuffled labels play the role of the truth (null true by construction),
    then the same test is run against further shuffles. Added after the results were seen."""
    s, bad, light = d['max'], d['bad'], d['light']
    base = s >= threshold_at_recall(s[bad], 0.95)
    blocks = [np.flatnonzero((bad == b) & (d['scene'] == q)) for b in (False, True) for q in np.unique(d['scene'][bad == b])]
    rng = np.random.default_rng([SEED, 43, CATS.index(c)])

    def shuffle():
        lab = light.copy()
        for i in blocks:
            lab[i] = light[rng.permutation(i)]
        return lab

    # inner label shuffles are shared by all outer ones; flags depend on the shuffle only
    inn = [shuffle() for _ in range(inner)]
    out = {}
    truth = [shuffle() for _ in range(outer)]
    for r in RULES:
        F = np.array([s >= oracle_thresholds(r, s, bad, l) for l in inn], float) - base      # (inner, images)
        G = np.array([s >= oracle_thresholds(r, s, bad, l) for l in truth], float) - base    # (outer, images)
        W = np.array([np.isin(l, bt.SHIFTS) & ~bad for l in truth], float)
        W /= W.sum(1, keepdims=True)
        V = np.array([np.isin(l, bt.SHIFTS) & ~bad for l in inn], float)
        V /= V.sum(1, keepdims=True)
        out[r] = (G * W).sum(1), W @ F.T, (F * V).sum(1)  # observed, null (ii) (outer, inner), null (i) (inner,)
    return out


def calibration(data, outer=2000, inner=N_PERM):
    """p values obtained when the null is true, per rule and evaluation."""
    with ProcessPoolExecutor(7) as ex:
        j = [ex.submit(calibration_job, c, data[c], outer, inner) for c in M7]
        j = [f.result() for f in j]
    out = {}
    for r in RULES:
        ob, n2, n1 = (np.mean([x[r][i] for x in j], axis=0) for i in range(3))
        out[r, 'true'] = (1 + (n2 <= ob[:, None] + 1e-9).sum(1)) / (1 + inner)  # p values of `outer` true-null data sets
        out[r, 'pseudo'] = (1 + (n1[None] <= ob[:, None] + 1e-9).sum(1)) / (1 + inner)
    return out


def new_false_alarms():
    df = pd.read_csv(R / 'figure1_zones_images.csv')
    s = pd.read_csv(R / 'superadd_image_scores.csv')
    s = s[s.label == 'good']
    thr = sz.thresholds(pd.read_csv(R / 'superadd_image_scores.csv'))
    reg = s[s.lighting == 'regular'].set_index(['category', 'scene']).score
    df['reg_fa'] = [int(reg[c, q] >= thr[c]) for c, q in zip(df.category, df.scene)]
    sp = df.lighting.isin(sz.LIGHTS)
    out = {'images': df[sp]}
    for name, sel in {'new': (df.false_alarm == 1) & (df.reg_fa == 0), 'both': (df.false_alarm == 1) & (df.reg_fa == 1)}.items():
        g = df.copy()
        g['false_alarm'] = sel.astype(int)
        t = sz.summarise(g, B, SEED)
        out[name] = t[(t.subset == 'false_alarm') & (t.scope == 'macro')].set_index('measure')
    return out


def augmentation_replay():
    """Sampled lighting augmentation of the training images (seed 0, per category), without any image."""
    import sys
    import torch
    sys.path.insert(0, str(bt.ROOT / "superadd/utils"))
    from industrial import synthetic_lighting as sl
    torch.set_num_threads(4)
    rows = []
    for c, (n, w, h) in {'can': (412, 2232, 1024), 'fabric': (387, 2448, 2048), 'fruit_jelly': (263, 2100, 1520),
                         'rice': (313, 2448, 2048), 'sheet_metal': (137, 4224, 1056), 'vial': (291, 1400, 1900),
                         'wallplugs': (293, 2448, 2048), 'walnuts': (432, 2448, 2048)}.items():
        n_bank = sum(i % 8 != 0 for i in range(n))
        for mode in ('spotlight', 'global_matched'):
            rng = np.random.default_rng(0)
            for i in range(n_bank):
                if rng.uniform() >= sl.A_AUGMENT['p']:
                    rows.append(dict(category=c, mode=mode, n=n, kind='none'))
                    continue
                kind = sl.A_AUGMENT['kinds'][int(rng.integers(0, 2))]
                p = sl.sample(rng, kind)
                # 1/8 grid: the field depends only on relative coordinates; budget within about 2 % of full size
                g = sl.log_gain_field(p, h // 8, w // 8)
                mean = float(g.mean())
                row = dict(category=c, mode=mode, n=n, kind=kind, budget=sl.budget(g), g_max=float(g.exp().max()), g_min=float(g.exp().min()),
                           spots=len(p.get('spots', [])))
                if mode == 'global_matched':
                    if kind == 'gradient':
                        g = torch.full_like(g, float(rng.choice([-1.0, 1.0])) * sl.budget(g))
                    else:
                        g = torch.full_like(g, sl.budget(g))
                    row.update(g_max=float(g.exp()[0, 0]), g_min=float(g.exp()[0, 0]))
                rows.append(row)
    return pd.DataFrame(rows)


def compute(workers=16, n_perm=N_PERM):
    data = load()
    with ProcessPoolExecutor(workers) as ex:
        j = {c: ex.submit(main_job, c, data[c]) for c in CATS}
        q = {(c, m): ex.submit(perm_job, c, data[c], m, n_perm) for c in M7 for m in ('scene', 'image')}
        z = ex.submit(new_false_alarms)
        a = ex.submit(augmentation_replay)
        res = {c: f.result() for c, f in j.items()}
        perm = {k: f.result() for k, f in q.items()}
        out = dict(point={c: r[0] for c, r in res.items()}, boot={c: r[1] for c, r in res.items()},
                   splits={c: r[2] for c, r in res.items()}, info={c: r[3] for c, r in res.items()},
                   perm=perm, zones=z.result(), aug=a.result(), n_perm=n_perm, calib=calibration(data))
    check(out)
    return out


def check(o):
    """Reproduce results/baseline_table.csv (point estimates and scene-bootstrap CIs)."""
    t = pd.read_csv(R / 'baseline_table.csv')
    n = 0
    for scope, cats in (('macro_excl_vial', M7), ('macro_all', CATS)):
        for x, y in (('spotlight', 'regular'), ('global_exposure', 'regular'), ('spotlight', 'global_exposure')):
            r = t[(t.scope == scope) & (t.condition == f'{x} - {y}')].iloc[0]
            v = np.mean([o['point'][c]['max', x, 'fpr'] - o['point'][c]['max', y, 'fpr'] for c in cats])
            b = np.mean([o['boot'][c]['max', x, 'fpr'] - o['boot'][c]['max', y, 'fpr'] for c in cats], axis=0)
            assert np.allclose([v, *np.percentile(b, [2.5, 97.5])], [r.fpr_r95, r.fpr_r95_lo, r.fpr_r95_hi], atol=6e-5), (scope, x, y)
            n += 1
    print(f'check: {n} deltas (value and CI) equal baseline_table.csv')
