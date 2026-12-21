"""Same-category comparison (EXPLORATORY, added 2026-12-21 after the pre-registration, on the professor's request).

In the 7-category table fruit_jelly has only shift_1, so shift_2/shift_3 (6 categories) and regular (7) are averaged
over different categories. Here every condition uses the same categories:
  same6 = categories with regular, over/underexposed and shift_1..3: can fabric rice sheet_metal wallplugs walnuts
  same5 = same6 without sheet_metal (its shift is a second ring light, not a spotlight)
Metrics, thresholds, seeds and resampling are those of eval/baseline_table.py and eval/compare.py: single lighting
conditions use the image bootstrap, groups and all differences the scene bootstrap, and per-category replicates are
the same random draws, so per-category numbers equal those of the existing tables.

Usage: python -m eval.same_category     -> results/same_category.csv, results/same_category.md
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eval import baseline_table as bt

R = bt.ROOT / 'results'
SAME6 = ['can', 'fabric', 'rice', 'sheet_metal', 'wallplugs', 'walnuts']
SCOPES = {'same6': SAME6, 'same5': [c for c in SAME6 if c != 'sheet_metal']}
CONDS = ['regular', 'overexposed', 'underexposed', 'shift_1', 'shift_2', 'shift_3', 'global_exposure', 'spotlight',
         'all_lighting']
DELTAS = [('spotlight', 'regular'), ('global_exposure', 'regular'), ('spotlight', 'global_exposure')]
METHODS = {'control_norm': '대조군 1: 이미지별 점수 정규화', 'c2': 'C-2: 조명 인지 임계값 맵',
           'globalaug': '대조군 2: 전역 밝기 증강', 'spotlightaug': 'A v1: 스포트라이트 증강'}
KEY = ['category', 'label', 'scene', 'lighting']
M = bt.METRICS


def load():
    df = pd.read_csv(R / 'superadd_image_scores.csv')
    for m in METHODS:
        d = pd.read_csv(R / f'{m}_image_scores.csv')[KEY + ['score']].rename(columns={'score': m})
        df = df.merge(d, on=KEY, validate='one_to_one')
    assert len(df) == 1084
    return df


def one_category(c, g, n_boot, seed):
    """Point estimates and replicates {who: {cond: {metric: value(s)}}}, replicates per bootstrap unit."""
    bad, light, scene = (g.label == 'bad').to_numpy(), g.lighting.to_numpy(str), g.scene.to_numpy(int)
    scores = {'baseline': g.score.to_numpy(float), **{m: g[m].to_numpy(float) for m in METHODS}}
    point = {w: bt.category_metrics(c, s, bad, light) for w, s in scores.items()}
    boot = {}
    for unit_id, unit in enumerate(['image', 'scene']):
        rng = np.random.default_rng([seed, unit_id, bt.CATEGORIES.index(c)])
        groups = bt.image_strata(light, bad) if unit == 'image' else bt.scene_clusters(scene, bad)
        who = ['baseline'] if unit == 'image' else list(scores)
        reps = {w: [] for w in who}
        for _ in range(n_boot):
            idx = bt.image_resample(rng, groups) if unit == 'image' else bt.scene_resample(rng, groups)
            for w in who:
                reps[w].append(bt.category_metrics(c, scores[w][idx], bad[idx], light[idx]))
        boot[unit] = {w: {k: {m: np.array([r[k][m] for r in reps[w]]) for m in M} for k in point[w]} for w in who}
    return point, boot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    df = load()
    groups = {c: g for c, g in df.groupby('category')}
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {c: ex.submit(one_category, c, groups[c], a.boot, a.seed) for c in bt.CATEGORIES}
        res = {c: f.result() for c, f in fut.items()}
    P = {c: r[0] for c, r in res.items()}
    B = {c: r[1] for c, r in res.items()}

    def row(scope, cats, kind, name, value, reps, n, unit):
        out = dict(analysis='탐색 분석', bootstrap=f'B={a.boot} seed={a.seed}', scope=scope, n_categories=len(cats),
                   kind=kind, name=name, n_good=n[0], n_bad=n[1], ci_unit=unit)
        for m in M:
            v = float(np.mean([value(c, m) for c in cats]))
            lo, hi = np.percentile(np.mean([reps(c, m) for c in cats], axis=0), [2.5, 97.5])
            out.update({m: v, f'{m}_lo': lo, f'{m}_hi': hi})
        return out

    def count(cats, cond):
        return tuple(sum(P[c]['baseline'][cond][k] for c in cats) for k in ('n_good', 'n_bad'))

    rows = []
    for scope, cats in {**SCOPES, **{c: [c] for c in bt.CATEGORIES}}.items():
        have = [k for k in CONDS if all(k in P[c]['baseline'] for c in cats)]
        for k in have:
            u = bt.ci_unit(k)
            rows.append(row(scope, cats, 'condition', k, lambda c, m: P[c]['baseline'][k][m],
                            lambda c, m: B[c][u]['baseline'][k][m], count(cats, k), u))
        for x, y in DELTAS:
            rows.append(row(scope, cats, 'delta', f'{x} - {y}',
                            lambda c, m: P[c]['baseline'][x][m] - P[c]['baseline'][y][m],
                            lambda c, m: B[c]['scene']['baseline'][x][m] - B[c]['scene']['baseline'][y][m],
                            count(cats, x), 'scene'))
        for w in METHODS:
            for k in ('spotlight', 'regular'):
                rows.append(row(scope, cats, 'method', f'{w} | {k}', lambda c, m: P[c][w][k][m] - P[c]['baseline'][k][m],
                                lambda c, m: B[c]['scene'][w][k][m] - B[c]['scene']['baseline'][k][m],
                                count(cats, k), 'scene'))
    t = pd.DataFrame(rows)
    check(t)
    t.to_csv(R / 'same_category.csv', index=False, float_format='%.4f')
    (R / 'same_category.md').write_text(markdown(t, a))
    print(f'wrote results/same_category.csv / .md ({len(t)} rows)')


def check(t):
    """Per-category rows must reproduce the existing tables (same draws)."""
    old = pd.read_csv(R / 'baseline_table.csv')
    n = 0
    for r in t[t.scope.isin(bt.CATEGORIES)].itertuples():
        if r.kind == 'method':
            w, k = r.name.split(' | ')
            if k != 'spotlight':
                continue
            o = pd.read_csv(R / f'compare_{w}.csv')
            o = o[(o.scope == r.scope) & (o.condition == k)].iloc[0]
            pairs = [(getattr(r, m + s), o[f'd_{m}{s}']) for m in M for s in ('', '_lo', '_hi')]
        else:
            o = old[(old.scope == r.scope) & (old.condition == r.name)].iloc[0]
            pairs = [(getattr(r, m + s), o[m + s]) for m in M for s in ('', '_lo', '_hi')]
        assert all(abs(x - y) < 6e-5 for x, y in pairs), (r.scope, r.name, pairs)
        n += 1
    print(f'check: {n} per-category rows equal baseline_table.csv / compare_*.csv')


def fmt(r, m, signed=False):
    p = '+' if signed else ''
    v, lo, hi = (round(getattr(r, m + s) * 100, 1) + 0.0 for s in ('', '_lo', '_hi'))
    return f'{v:{p}.1f} [{lo:{p}.1f}, {hi:{p}.1f}]'


NAME = {'global_exposure': '전역 노출 그룹', 'spotlight': '국소 조명 그룹 (shift_1~3)', 'all_lighting': '전체 조명',
        'spotlight - regular': '국소 조명 − regular', 'global_exposure - regular': '전역 노출 − regular',
        'spotlight - global_exposure': '국소 조명 − 전역 노출'}


def table(t, scope, kind):
    s = kind != 'condition'
    d = 'Δ' if s else ''
    out = [f"| {'조건' if kind == 'condition' else '비교'} | n 정상/불량 | {d}FPR@R95 | {d}FPR@R90 | {d}이미지 AUROC | CI 단위 |",
           '|---|---:|---:|---:|---:|---|']
    for r in t[(t.scope == scope) & (t.kind == kind)].itertuples():
        name = r.name
        if kind == 'method':
            w, k = name.split(' | ')
            if k != 'spotlight':
                continue
            name = METHODS[w]
        out.append(f'| {NAME.get(name, name)} | {r.n_good}/{r.n_bad} | {fmt(r, "fpr_r95", s)} | {fmt(r, "fpr_r90", s)} | '
                   f'{fmt(r, "auroc", s)} | {r.ci_unit} |')
    return '\n'.join(out)


def category_table(t):
    g = lambda c, k: next(t[(t.scope == c) & (t.name == k)].itertuples())
    total = sum(g(c, 'spotlight - regular').fpr_r95 for c in SAME6)
    out = ['| 범주 | regular FPR@R95 (%) | 국소 조명 FPR@R95 (%) | 차이 (%p, 95% CI) | 6범주 Δ에 대한 기여 (%p) | n regular 정상 | n 국소 정상 | n 불량 (임계값용 전체) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    order = sorted(SAME6, key=lambda c: -g(c, 'spotlight - regular').fpr_r95)
    for c in order + ['fruit_jelly', 'vial']:
        a, b, d = g(c, 'regular'), g(c, 'spotlight'), g(c, 'spotlight - regular')
        name = {'sheet_metal': 'sheet_metal †', 'fruit_jelly': '(참고) fruit_jelly, shift_1만', 'vial': '(참고) vial'}.get(c, c)
        share = f'{d.fpr_r95 / 6 * 100 + 0.0:+.1f}' if c in SAME6 else '–'
        out.append(f"| {name} | {a.fpr_r95 * 100:.1f} | {b.fpr_r95 * 100:.1f} | {fmt(d, 'fpr_r95', True)} | {share} | "
                   f"{a.n_good} | {b.n_good} | {g(c, 'all_lighting').n_bad} |")
    out.append(f'| **6개 범주 macro** | | | | **{total / 6 * 100:+.1f}** | | | |')
    return '\n'.join(out)


def markdown(t, a):
    return f'''# 같은 범주 비교 (탐색 분석)

**탐색 분석이다.** 사전 등록(2026-12-08)에 없으며, 결과를 본 뒤 교수님 지적에 따라 2026-12-21에 추가했다. 판정에 쓰지 않는다.

7개 범주 표에서는 fruit_jelly에 shift_1만 있어 조명 조건마다 평균하는 범주가 다르다. 여기서는 모든 조건이 있는 범주만 쓴다.
6개 범주 = {', '.join(SAME6)}. 5개 범주 = 여기서 sheet_metal(두 번째 링 조명)을 뺀 것.
단위는 % 또는 %p, 괄호는 95% 부트스트랩 CI (B={a.boot}, 시드 {a.seed}). 단일 조명은 이미지, 그룹과 Δ는 scene 재표집. 지표와 임계값 규칙은 `baseline_table.md`와 같다. Δ 행의 n은 앞 조건의 장수다.

## 6개 범주: 조건별

{table(t, 'same6', 'condition')}

## 6개 범주: 조명 간 차이 (%p)

{table(t, 'same6', 'delta')}

## 5개 범주 (sheet_metal 제외): 조건별

{table(t, 'same5', 'condition')}

## 5개 범주: 조명 간 차이 (%p)

{table(t, 'same5', 'delta')}

## 방법별 국소 조명 Δ (기준선 대비 paired, %p)

### 6개 범주

{table(t, 'same6', 'method')}

### 5개 범주

{table(t, 'same5', 'method')}

## 범주별: 국소 조명 − regular (차이가 큰 순서)

{category_table(t)}

† sheet_metal의 shift는 스포트라이트가 아니라 두 번째 링 조명. 임계값은 범주마다 불량 이미지 전체(모든 조명)로 하나를 정한다. 범주별 정상 이미지가 4~12 scene뿐이어서 CI가 넓고 FPR 값이 거칠다.
CI [0.0, 0.0]은 재표집할 변동이 없었다는 뜻이지 불확실성이 없다는 뜻이 아니다.

재현: `python -m eval.same_category`
'''


if __name__ == '__main__':
    main()
