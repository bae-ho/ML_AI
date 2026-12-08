"""Baseline table: image-level FPR at fixed recall and AUROC per lighting condition, with bootstrap CIs.

Protocol
- Image score: max of the raw anomaly map (results/superadd_image_scores.csv, see eval/image_scores.py).
- Metrics are computed per category; overall numbers are macro averages over categories.
- FPR@recall r: per category, one threshold is set on *all* bad images of the category (all lighting
  conditions) so that recall >= r; the same threshold is applied to the good images of every
  lighting condition / group.
- AUROC: full image-level AUROC between good and bad images of the same condition / group.
- 95 % CI (percentile bootstrap, B replicates, fixed seed), the whole pipeline (threshold included)
  is recomputed in every replicate:
    * single lighting condition  -> image bootstrap: images resampled within (category, lighting, label)
    * groups, all-lighting rows, differences between conditions -> scene (cluster) bootstrap:
      scenes resampled within (category, label); a drawn scene brings all its lighting variants.
  Macro CIs average the per-category replicate values replicate by replicate.
- Groups: global_exposure = overexposed + underexposed; spotlight = shift_1..4 (all additional
  light sources; for sheet_metal the shift is a second ring light, not a spotlight);
  spotlight_excl_sheet_metal = spotlight without the sheet_metal category.

Usage: python -m eval.baseline_table [--scores results/superadd_image_scores.csv] [--boot 2000] [--seed 20261208]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.metrics import auroc, fpr_at_threshold, threshold_at_recall

CATEGORIES = ['can', 'fabric', 'fruit_jelly', 'rice', 'sheet_metal', 'vial', 'wallplugs', 'walnuts']
SHIFTS = ['shift_1', 'shift_2', 'shift_3', 'shift_4']
SINGLE = ['regular', 'overexposed', 'underexposed'] + SHIFTS
# condition -> (lighting conditions pooled, categories excluded)
CONDITIONS = {c: ([c], set()) for c in SINGLE}
CONDITIONS.update({
    'global_exposure': (['overexposed', 'underexposed'], set()),
    'spotlight': (SHIFTS, set()),
    'spotlight_excl_sheet_metal': (SHIFTS, {'sheet_metal'}),
    'spotlight_excl_can': (SHIFTS, {'can'}),  # reference: can fails even under regular lighting
    'all_lighting': (SINGLE, set()),
})
DELTAS = [('spotlight', 'regular'), ('spotlight_excl_sheet_metal', 'regular'), ('spotlight_excl_can', 'regular'),
          ('global_exposure', 'regular'), ('spotlight', 'global_exposure')]
RECALLS = {'fpr_r95': 0.95, 'fpr_r90': 0.90}  # FPR@R95 is the primary metric; FPR@R90 and AUROC secondary
METRICS = list(RECALLS) + ['auroc']
# macro_excl_vial = main figure (vial reported as its own row); macro_all = appendix
SCOPES = {'macro_excl_vial': [c for c in CATEGORIES if c != 'vial'], 'macro_all': CATEGORIES}
REPORT = {'macro_excl_vial': 'main', 'macro_all': 'appendix'}
ROOT = Path(__file__).resolve().parent.parent


def ci_unit(condition: str) -> str:
    return 'image' if condition in SINGLE else 'scene'


def category_metrics(category, score, bad, light):
    """{condition: {n_good, n_bad, fpr_r90, fpr_r95, auroc}} for one category (one sample)."""
    thresholds = {m: threshold_at_recall(score[bad], r) for m, r in RECALLS.items()}
    out = {}
    for cond, (lights, excluded) in CONDITIONS.items():
        if category in excluded:
            continue
        sel = np.isin(light, lights)
        good, bad_s = score[sel & ~bad], score[sel & bad]
        if len(good) == 0:
            continue  # condition not present for this category
        res = {'n_good': len(good), 'n_bad': len(bad_s), 'auroc': auroc(good, bad_s)}
        res.update({m: fpr_at_threshold(good, t) for m, t in thresholds.items()})
        out[cond] = res
    return out


def image_strata(light, bad):
    """Index arrays of the (lighting, label) strata used by the image bootstrap."""
    return [np.flatnonzero((light == l) & (bad == b)) for l in np.unique(light) for b in (False, True)
            if np.any((light == l) & (bad == b))]


def scene_clusters(scene, bad):
    """Per label: list of index arrays, one per scene (all lighting variants of that scene)."""
    return [[np.flatnonzero((bad == b) & (scene == s)) for s in np.unique(scene[bad == b])] for b in (False, True)]


def image_resample(rng, strata):
    return np.concatenate([rng.choice(m, size=len(m), replace=True) for m in strata])


def scene_resample(rng, clusters):
    idx = []
    for per_label in clusters:
        for k in rng.integers(0, len(per_label), size=len(per_label)):
            idx.append(per_label[k])
    return np.concatenate(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', type=Path, default=ROOT / 'results/superadd_image_scores.csv')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/baseline_table')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261208)
    args = ap.parse_args()

    df = pd.read_csv(args.scores)
    data = {c: (g.score.to_numpy(float), (g.label == 'bad').to_numpy(), g.lighting.to_numpy(str),
                g.scene.to_numpy(int)) for c, g in df.groupby('category')}

    point = {c: category_metrics(c, s, b, l) for c, (s, b, l, _) in data.items()}

    # boot[unit][category][condition][metric] -> array(B)
    boot = {}
    for unit_id, unit in enumerate(['image', 'scene']):
        boot[unit] = {}
        for cat_id, (c, (s, b, l, sc)) in enumerate(data.items()):
            rng = np.random.default_rng([args.seed, unit_id, cat_id])
            groups = image_strata(l, b) if unit == 'image' else scene_clusters(sc, b)
            reps = []
            for _ in range(args.boot):
                idx = image_resample(rng, groups) if unit == 'image' else scene_resample(rng, groups)
                reps.append(category_metrics(c, s[idx], b[idx], l[idx]))
            boot[unit][c] = {cond: {m: np.array([r[cond][m] for r in reps]) for m in METRICS}
                             for cond in point[c]}

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)

    rows = []

    def add_row(scope, cond, cats, pt_vals, boot_vals, n_good, n_bad, kind='condition'):
        row = dict(kind=kind, report=REPORT.get(scope, 'category'), scope=scope, condition=cond, n_categories=len(cats), categories=' '.join(cats),
                   n_good=n_good, n_bad=n_bad, ci_unit=ci_unit(cond) if kind == 'condition' else 'scene')
        for m in METRICS:
            lo, hi = ci(boot_vals[m])
            row.update({m: pt_vals[m], f'{m}_lo': lo, f'{m}_hi': hi})
        rows.append(row)

    for cond in CONDITIONS:
        unit = ci_unit(cond)
        for c in CATEGORIES:
            if cond in point[c]:
                p = point[c][cond]
                add_row(c, cond, [c], p, boot[unit][c][cond], p['n_good'], p['n_bad'])
        for scope, scope_cats in SCOPES.items():
            cats = [c for c in scope_cats if cond in point[c]]
            if not cats:
                continue  # e.g. shift_4 exists only for vial
            pt = {m: float(np.mean([point[c][cond][m] for c in cats])) for m in METRICS}
            bv = {m: np.mean([boot[unit][c][cond][m] for c in cats], axis=0) for m in METRICS}
            add_row(scope, cond, cats, pt, bv, sum(point[c][cond]['n_good'] for c in cats),
                    sum(point[c][cond]['n_bad'] for c in cats))

    for a, b in DELTAS:
        name = f'{a} - {b}'
        per_cat = {}
        for c in CATEGORIES:
            if a in point[c] and b in point[c]:
                pt = {m: point[c][a][m] - point[c][b][m] for m in METRICS}
                bv = {m: boot['scene'][c][a][m] - boot['scene'][c][b][m] for m in METRICS}
                per_cat[c] = (pt, bv)
                add_row(c, name, [c], pt, bv, point[c][a]['n_good'], point[c][a]['n_bad'], kind='delta')
        for scope, scope_cats in SCOPES.items():
            cats = [c for c in scope_cats if c in per_cat]
            if not cats:
                continue
            pt = {m: float(np.mean([per_cat[c][0][m] for c in cats])) for m in METRICS}
            bv = {m: np.mean([per_cat[c][1][m] for c in cats], axis=0) for m in METRICS}
            add_row(scope, name, cats, pt, bv, sum(point[c][a]['n_good'] for c in cats),
                    sum(point[c][a]['n_bad'] for c in cats), kind='delta')

    table = pd.DataFrame(rows)
    table.insert(0, 'bootstrap', f'B={args.boot} seed={args.seed}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix('.csv'), index=False, float_format='%.4f')
    args.out.with_suffix('.md').write_text(to_markdown(table, args))
    print(f'wrote {args.out}.csv / .md ({len(table)} rows)')


# ---------------------------------------------------------------- markdown
LABEL = {'global_exposure': '전역 노출 그룹 (over+under)', 'spotlight': '국소 조명 그룹 (shift_*)',
         'spotlight_excl_sheet_metal': '국소 조명 그룹, sheet_metal 제외',
         'spotlight_excl_can': '(참고) 국소 조명 그룹, can 제외 ‡', 'all_lighting': '전체 조명'}


def fmt(row, m, signed=False):
    v, lo, hi = (getattr(row, k) * 100 for k in (m, f'{m}_lo', f'{m}_hi'))
    s = '+' if signed else ''
    return f'{v:{s}.1f} [{lo:{s}.1f}, {hi:{s}.1f}]'


def cond_label(row):
    label = LABEL.get(row.condition, row.condition)
    if 'sheet_metal' in row.categories.split() and row.condition in SHIFTS + ['spotlight', 'spotlight_excl_can', 'all_lighting']:
        label += ' †'
    return label


def section(table, scope, kind='condition'):
    t = table[(table.scope == scope) & (table.kind == kind)]
    signed = kind == 'delta'
    if signed:
        head = ('| 비교 | 범주 수 | n 정상/불량 (앞 조건) | **ΔFPR@R95 (%p)** | ΔFPR@R90 (%p) | ΔAUROC (%p) | CI 단위 |\n'
                '|---|---:|---:|---:|---:|---:|---|\n')
    else:
        head = ('| 조건 | 범주 수 | n 정상/불량 | **FPR@R95 (%)** | FPR@R90 (%) | AUROC (%) | CI 단위 |\n'
                '|---|---:|---:|---:|---:|---:|---|\n')
    body = ''.join(
        f"| {cond_label(r) if not signed else r.condition} | {r.n_categories} | {r.n_good}/{r.n_bad} | "
        f"**{fmt(r, 'fpr_r95', signed)}** | {fmt(r, 'fpr_r90', signed)} | {fmt(r, 'auroc', signed)} | {r.ci_unit} |\n"
        for r in t.itertuples())
    return head + body


def can_note(table):
    r = table[(table.scope == 'can') & (table.condition == 'regular') & (table.kind == 'condition')].iloc[0]
    return (f'‡ can: regular 조명에서도 FPR@R95 {r.fpr_r95 * 100:.1f}%, AUROC {r.auroc * 100:.1f}%로 기준선이 '
            '조명과 무관하게 거의 동작하지 않는다(원본 픽셀 SegF1도 0.00). can이 macro 수치를 끌어올리므로 '
            '"can 제외 국소 조명 그룹"을 참고 행으로 함께 보고한다.\n')


def to_markdown(table, args):
    md = ['# SuperADD 기준선: 조명 조건별 이미지 단위 지표 (MVTec AD 2 test_public)\n',
          f'이미지 점수 = 원래 anomaly map 최댓값(정규화 없음). 값은 % 단위, 괄호는 95% 부트스트랩 CI '
          f'(B={args.boot}, seed={args.seed}). **주 지표 FPR@R95**, 보조 지표 FPR@R90·AUROC. '
          'FPR@R95/R90 = 범주마다 불량 이미지 전체에서 recall 0.95/0.90이 되는 임계값을 하나 정하고, '
          '그 임계값을 각 조건의 정상 이미지에 적용한 오탐지율. 전체 수치는 범주별 값의 macro 평균이며, '
          '**주 수치는 vial을 뺀 7개 범주 macro**(vial은 별도 행, 8개 범주 macro는 부록). '
          'CI 단위: image = (범주, 조명, 라벨) 안에서 이미지 재표집, scene = (범주, 라벨) 안에서 scene 재표집. '
          '† sheet_metal의 shift는 스포트라이트가 아니라 두 번째 링 조명.\n',
          can_note(table),
          '## 주 수치: 7개 범주 macro (vial 제외)\n', section(table, 'macro_excl_vial'),
          '\n## vial (별도 행)\n', section(table, 'vial'),
          '\n## 조명 간 비교 (Δ, scene 부트스트랩)\n', '### 주 수치: 7개 범주 macro (vial 제외)\n',
          section(table, 'macro_excl_vial', 'delta'),
          '\n### vial\n', section(table, 'vial', 'delta'),
          '\n## 부록 A. 8개 범주 macro (vial 포함)\n', section(table, 'macro_all'),
          '\n### 조명 간 비교 (Δ), 8개 범주 macro\n', section(table, 'macro_all', 'delta'),
          '\n## 부록 B. 범주별 표\n']
    for c in CATEGORIES:
        if c == 'vial':
            continue
        md += [f'\n### {c}\n', section(table, c), '\n', section(table, c, 'delta')]
    return '\n'.join(md)


if __name__ == '__main__':
    main()
