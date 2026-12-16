"""Upper bound for lighting-aware thresholds (module C family): oracle per-lighting thresholds.

Question: if the image threshold could be set separately for every lighting condition *using the
test labels* (an oracle), how far would the spotlight-group FPR@R95 fall? If even the oracle barely
reduces it, no threshold correction keyed to lighting can fix the false positives: the scores of
spotlight good images overlap the scores of spotlight bad images, i.e. ranking, not calibration, fails.

Rules compared (per category, image score = max of the anomaly map, same as eval/baseline_table.py)
- baseline        one threshold: recall 0.95 over all bad images of the category (the paper metric).
- oracle_matched  one threshold per lighting condition, raised as far as possible while detecting exactly
                  the bad images the baseline detects in that condition (same recall in every condition,
                  so FPR can only fall). The cleanest "free" per-lighting correction.
- oracle_group    one threshold per lighting group {regular, global exposure, spotlight}, each set
                  to recall 0.95 on that group's own bad images.
- oracle_cond     one threshold per lighting condition, recall 0.95 on that condition's own bad images.
                  Within a condition this is the best possible threshold at R95 = the ROC operating point.
- oracle_budget   one threshold per lighting condition, chosen jointly (exact DP) to minimise the
                  total number of flagged good images subject to the *overall* recall >= 0.95, i.e.
                  the same constraint the baseline satisfies; recall may be moved between conditions.
                  This is the most generous per-lighting scalar threshold possible.
Note: a condition has only ~15 bad images per category, so "recall 0.95 within a condition" means
ceil(0.95*15) = 15, i.e. recall 1.0; oracle_cond / oracle_group are therefore stricter than the baseline
in recall and are reported for completeness only. oracle_matched and oracle_budget are the main bounds.
Caveat: C-2 uses a spatial threshold map, not a scalar per condition, so these are bounds for scalar
per-lighting thresholds (oracle lighting label, oracle labels). A spatial map is bounded by them only
insofar as its effect is a per-image rescaling of the maximum.

CI: scene (cluster) bootstrap, as for groups in eval/baseline_table.py; the whole pipeline incl. the
thresholds is recomputed in each replicate; Δ = rule - baseline on the same replicate (paired).

Usage: python -m eval.oracle_threshold [--scores results/superadd_image_scores.csv] [--out results/oracle_threshold]
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from eval.baseline_table import CATEGORIES, SHIFTS, scene_clusters, scene_resample
from eval.metrics import threshold_at_recall

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {'regular': ['regular'], 'global_exposure': ['overexposed', 'underexposed'], 'spotlight': SHIFTS}
RULES = ['baseline', 'oracle_matched', 'oracle_budget', 'oracle_group', 'oracle_cond']
REPORT = ['regular', 'global_exposure', 'spotlight', 'all_lighting']  # good-image FPR reported for these
RECALL = 0.95
SCOPES = {'macro_excl_vial': [c for c in CATEGORIES if c != 'vial'], 'macro_all': CATEGORIES}


def group_of(light):
    return np.array([next(g for g, ls in GROUPS.items() if l in ls) for l in light])


def budget_flags(score, bad, light, recall):
    """Exact DP: per-condition thresholds minimising #flagged good, s.t. #detected bad >= ceil(recall*N)."""
    conds = np.unique(light)
    need = math.ceil(recall * bad.sum() - 1e-9)
    n_tot = int(bad.sum())
    dp = np.zeros(n_tot + 1)
    dp[1:] = np.inf
    choice = []
    for c in conds:
        b = np.sort(score[bad & (light == c)])[::-1]
        g = score[~bad & (light == c)]
        fp = np.array([0] + [int((g >= t).sum()) for t in b], float)  # detect top-k bad -> fp[k]
        n = len(b)
        new = np.full(n_tot + 1, np.inf)
        arg = np.zeros(n_tot + 1, int)
        for k in range(n + 1):
            cand = np.full(n_tot + 1, np.inf)
            cand[k:] = dp[:n_tot + 1 - k] + fp[k]
            better = cand < new
            new[better], arg[better] = cand[better], k
        dp = new
        choice.append((c, b, arg))
    j = need + int(np.argmin(dp[need:]))
    thr = {}
    for c, b, arg in reversed(choice):
        k = arg[j]
        thr[c] = b[k - 1] if k > 0 else np.inf
        j -= k
    return np.array([thr[l] for l in light])


def thresholds(rule, score, bad, light):
    """Per-image threshold array for one rule."""
    if rule == 'baseline':
        return np.full(len(score), threshold_at_recall(score[bad], RECALL))
    if rule == 'oracle_budget':
        return budget_flags(score, bad, light, RECALL)
    if rule == 'oracle_matched':
        t0 = threshold_at_recall(score[bad], RECALL)
        out = np.empty(len(score))
        for c in np.unique(light):
            b = np.sort(score[bad & (light == c)])[::-1]
            k = int((b >= t0).sum())  # bad images the baseline detects in this condition
            out[light == c] = b[k - 1] if k > 0 else np.inf
        return out
    keys = group_of(light) if rule == 'oracle_group' else light
    out = np.empty(len(score))
    for k in np.unique(keys):
        m = keys == k
        out[m] = threshold_at_recall(score[m & bad], RECALL)
    return out


def category_metrics(score, bad, light):
    """{rule: {report_group: (fpr, recall)}}"""
    grp = group_of(light)
    res = {}
    for rule in RULES:
        flag = score >= thresholds(rule, score, bad, light)
        r = {}
        for g in REPORT:
            m = np.ones(len(score), bool) if g == 'all_lighting' else grp == g
            if not np.any(m & ~bad):
                continue
            r[g] = (flag[m & ~bad].mean(), flag[m & bad].mean())
        res[rule] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', type=Path, default=ROOT / 'results/superadd_image_scores.csv')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/oracle_threshold')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    args = ap.parse_args()
    df = pd.read_csv(args.scores)
    data = {c: (g.score.to_numpy(float), (g.label == 'bad').to_numpy(), g.lighting.to_numpy(str), g.scene.to_numpy(int))
            for c, g in df.groupby('category')}

    point, boot = {}, {}
    for ci, (c, (s, b, l, sc)) in enumerate(data.items()):
        point[c] = category_metrics(s, b, l)
        rng = np.random.default_rng([args.seed, 7, ci])
        cl = scene_clusters(sc, b)
        reps = []
        for _ in range(args.boot):
            idx = scene_resample(rng, cl)
            reps.append(category_metrics(s[idx], b[idx], l[idx]))
        boot[c] = {rule: {g: np.array([[r[rule][g][0], r[rule][g][1]] for r in reps]) for g in point[c][rule]}
                   for rule in RULES}
        print(c, 'done', flush=True)

    rows = []
    for scope, cats in list(SCOPES.items()) + [(c, [c]) for c in CATEGORIES]:
        for g in REPORT:
            cs = [c for c in cats if g in point[c]['baseline']]
            if not cs:
                continue
            base_pt = np.mean([point[c]['baseline'][g][0] for c in cs])
            base_bt = np.mean([boot[c]['baseline'][g][:, 0] for c in cs], axis=0)
            for rule in RULES:
                pt = np.mean([point[c][rule][g][0] for c in cs])
                rec = np.mean([point[c][rule][g][1] for c in cs])
                bt = np.mean([boot[c][rule][g][:, 0] for c in cs], axis=0)
                lo, hi = np.percentile(bt, [2.5, 97.5])
                dlo, dhi = np.percentile(bt - base_bt, [2.5, 97.5])
                rows.append(dict(scope=scope, group=g, rule=rule, n_categories=len(cs), fpr_r95=pt, fpr_lo=lo, fpr_hi=hi,
                                 recall=rec, d_fpr=pt - base_pt, d_lo=dlo, d_hi=dhi))
    t = pd.DataFrame(rows)
    t.insert(0, 'bootstrap', f'B={args.boot} seed={args.seed} scene')
    t.to_csv(args.out.with_suffix('.csv'), index=False, float_format='%.4f')
    args.out.with_suffix('.md').write_text(to_md(t, args))
    print(f'wrote {args.out}.csv / .md')


NAME = {'baseline': '기준선: 범주당 임계값 1개', 'oracle_matched': '오라클: 조건별 임계값, 조건별 recall을 기준선과 동일하게 유지',
        'oracle_group': '오라클: 조명 그룹별 임계값',
        'oracle_cond': '오라클: 조명 조건별 임계값', 'oracle_budget': '오라클: 조건별 임계값, 전체 recall 0.95 제약 하 FP 최소(DP)'}
NAME['oracle_group'] += ' (그룹 안 recall 0.95, 참고)'
NAME['oracle_cond'] += ' (조건 안 recall 0.95 = 사실상 1.0, 참고)'
GNAME = {'regular': 'regular', 'global_exposure': '전역 노출', 'spotlight': '국소 조명', 'all_lighting': '전체'}


def to_md(t, args):
    def sec(scope):
        out = ['| 임계값 규칙 | ' + ' | '.join(f'{GNAME[g]} FPR@R95 (%) | {GNAME[g]} Δ (%p) | {GNAME[g]} recall' for g in ['spotlight', 'regular']) + ' |',
               '|---|' + '---:|' * 6]
        for rule in RULES:
            cells = []
            for g in ['spotlight', 'regular']:
                r = t[(t.scope == scope) & (t.group == g) & (t.rule == rule)]
                if r.empty:
                    cells += ['–'] * 3
                    continue
                r = r.iloc[0]
                cells += [f'{r.fpr_r95*100:.1f} [{r.fpr_lo*100:.1f}, {r.fpr_hi*100:.1f}]',
                          '–' if rule == 'baseline' else f'{r.d_fpr*100:+.1f} [{r.d_lo*100:+.1f}, {r.d_hi*100:+.1f}]',
                          f'{r.recall*100:.1f}']
            out.append(f'| {NAME[rule]} | ' + ' | '.join(cells) + ' |')
        return '\n'.join(out) + '\n'
    md = ['# 조명별 오라클 임계값 상한 (SuperADD 기준선 점수, test_public)\n',
          f'이미지 점수 = anomaly map 최댓값. FPR = 정상 이미지 중 임계값 이상 비율, recall = 같은 그룹 불량 이미지 검출률. '
          f'괄호는 scene 부트스트랩 95% CI (B={args.boot}, seed={args.seed}), Δ는 같은 replicate의 기준선 대비 paired 차이. '
          '오라클은 test 라벨과 조명 라벨을 보고 임계값을 정하므로 실제 방법이 아니라 상한이다.\n',
          '## 주 수치: 7개 범주 macro (vial 제외)\n', sec('macro_excl_vial'),
          '\n## 부록: 8개 범주 macro\n', sec('macro_all'), '\n## 부록: 범주별\n']
    for c in CATEGORIES:
        md += [f'\n### {c}\n', sec(c)]
    return '\n'.join(md)


if __name__ == '__main__':
    main()
