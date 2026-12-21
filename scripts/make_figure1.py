"""EXPLORATORY (not pre-registered) Figure 1 and results/figure1.md, from the output of eval.spotlight_peak.

Usage (repo root): python -m eval.spotlight_peak && python scripts/make_figure1.py
Writes results/figure1.pdf, results/figure1.png and results/figure1.md. Greyscale-safe: marks differ by
lightness, hatch and shape, not by hue.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import cv2
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from demo import set_font  # noqa: E402
from eval.spotlight_peak import CATEGORIES, MACRO, RULES, brightness_ratio  # noqa: E402

INK, GREY = '#1a1a1a', '#666666'
ORDER = MACRO + ['macro7', 'vial']
NAME = {'macro7': '7개 범주\nmacro', 'sheet_metal': 'sheet_metal†', 'fruit_jelly': 'fruit_jelly'}


def pick_examples(df):
    """README rule: false alarms, area 5-50 %, no sheet_metal/vial, by score/threshold, distinct categories,
    2 inside + 1 outside. If fewer inside categories exist, the slot goes to the next outside category."""
    q = df[(df.false_alarm == 1) & ~df.category.isin(['sheet_metal', 'vial']) & df.area_main.between(0.05, 0.5)]
    q = q.assign(rel=q.score / q.threshold).sort_values('rel', ascending=False)
    inside = q[q.hit_main == 1].drop_duplicates('category').head(2)
    outside = q[(q.hit_main == 0) & ~q.category.isin(inside.category)].drop_duplicates('category')
    return pd.concat([inside, outside.head(3 - len(inside))])


def draw_overlay(ax, region, y, x):
    if region.any():
        for color, lw in (('black', 2.4), ('white', 1.1)):
            ax.contour(region.astype(float), [0.5], colors=color, linewidths=lw)
    ax.plot(x, y, marker='o', ms=11, mfc='none', mec='black', mew=3.2)
    ax.plot(x, y, marker='o', ms=11, mfc='none', mec='white', mew=1.5)


def figure(df, s, args):
    ex = pick_examples(df)
    fig = plt.figure(figsize=(7.2, 8.6))
    top = fig.add_gridspec(len(ex), 3, left=0.075, right=0.985, top=0.905, bottom=0.42, wspace=0.04, hspace=0.12)
    for i, r in enumerate(ex.itertuples()):
        d = args.data / r.category / 'test_public/good'
        amap = np.load(args.maps / r.category / 'good' / f'{r.stem}.npy').astype(np.float32)
        h, w = amap.shape
        reg_path, path = d / f'{r.scene:03d}_regular.png', d / f'{r.stem}.png'
        region = RULES['main'](brightness_ratio(path, reg_path, (h, w)))
        for j in range(3):
            ax = fig.add_subplot(top[i, j])
            if j < 2:
                img = cv2.imread(str([reg_path, path][j]), cv2.IMREAD_COLOR)
                img = cv2.resize(img, (2 * w, 2 * h), interpolation=cv2.INTER_AREA)
                ax.imshow(img[..., ::-1], extent=(-0.5, w - 0.5, h - 0.5, -0.5))
            else:
                ax.imshow(amap, cmap='gray')
            if j:
                draw_overlay(ax, region, r.peak_y, r.peak_x)
            ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5), xticks=[], yticks=[])
            if i == 0:
                ax.set_title(['regular 원본', '국소 조명 원본', 'anomaly map (밝을수록 이상)'][j], fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f'{r.category}\n{r.stem[:3]}, {r.lighting}', fontsize=8.5, color=INK)
            if j == 2:
                t = ax.text(0.02, 0.04, '영역 안' if r.hit_main == 1 else '영역 밖', transform=ax.transAxes, ha='left',
                            fontsize=9, color='white', weight='bold')
                t.set_path_effects([pe.withStroke(linewidth=2.5, foreground='black')])
    fig.text(0.012, 0.93, '(a)', fontsize=11, weight='bold')
    halo = [pe.withStroke(linewidth=3, foreground='black')]
    fig.legend(handles=[Line2D([], [], color='white', lw=1.3, path_effects=halo, label='스포트라이트 영역 (밝기 비율 ≥ 1.25)'),
                        Line2D([], [], ls='', marker='o', ms=8, mfc='none', mec='white', mew=1.4, path_effects=halo,
                               label='anomaly map 최댓값 위치')],
               loc='upper center', bbox_to_anchor=(0.53, 0.415), ncol=2, frameon=False, fontsize=8.5)

    ax = fig.add_axes([0.095, 0.115, 0.89, 0.225])
    m = s[(s.rule == 'main') & (s.subset == 'all')].set_index('scope').loc[ORDER]
    x = np.arange(len(ORDER), dtype=float)
    x[len(MACRO):] += 0.35
    x[-1] += 0.35
    hit, area = m.hit.to_numpy() * 100, m.area.to_numpy() * 100
    err = np.abs(np.stack([hit - m.hit_lo * 100, m.hit_hi * 100 - hit]))
    ax.bar(x - 0.19, hit, 0.34, color='#333333', edgecolor='#333333', lw=0.8)
    ax.bar(x + 0.19, area, 0.34, color='white', edgecolor='#333333', hatch='/////', lw=0.8)
    ax.errorbar(x - 0.19, hit, yerr=err, fmt='none', ecolor='#8c8c8c', elinewidth=1.3, capsize=3)
    for k in range(len(x)):
        ax.text(x[k] - 0.19, m.hit_hi.iloc[k] * 100 + 1.5, f'{hit[k]:.1f}', ha='center', fontsize=7.5, color=INK)
        ax.text(x[k] + 0.19, area[k] + 1.5, f'{area[k]:.1f}', ha='center', fontsize=7.5, color=GREY)
    labels = []
    for c in ORDER:
        g = df[df.category.isin(MACRO)] if c == 'macro7' else df[df.category == c]
        labels.append(f'{NAME.get(c, c)}\n({int((g.area_main > 0).sum())}/{len(g)})')
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel('영역 안 비율 (%)', fontsize=8.5)
    ax.set_ylim(0, 85)
    ax.tick_params(axis='y', labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(handles=[Patch(fc='#333333', ec='#333333', label='관측: 최댓값이 영역 안에 있는 비율 (95% CI)'),
                       Patch(fc='white', ec='#333333', hatch='/////', label='무작위 기대: 영역의 면적 비율')],
              loc='upper right', frameon=False, fontsize=8)
    fig.text(0.012, 0.345, '(b)', fontsize=11, weight='bold')
    fig.text(0.5, 0.965, '탐색 분석 (사전 등록 밖): 최댓값 위치와 스포트라이트 영역', ha='center', fontsize=11, weight='bold',
             color=INK)
    fig.text(0.5, 0.945, '국소 조명(shift_1~3) 정상 이미지, SuperADD 기준선. 예시는 모두 오탐이다.', ha='center', fontsize=8.5, color=GREY)
    fig.text(0.012, 0.012, '범주 아래 괄호: 기준을 넘는 영역이 있는 이미지 수/전체. vial은 macro에서 제외. '
             '† 스포트라이트가 아니라 두 번째 링 조명.\n이미지: MVTec AD 2 (CC BY-NC-SA 4.0), 크기 조정·표시 추가.',
             fontsize=7, color=GREY, linespacing=1.5)
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'results/figure1.{ext}', dpi=300)
    plt.close(fig)
    return ex


def cell(r, m, signed=False):
    p = '+' if signed else ''
    v, lo, hi = (round(r[k] * 100, 1) + 0.0 for k in (m, m + '_lo', m + '_hi'))  # + 0.0 turns -0.0 into 0.0
    return f'{v:{p}.1f} [{lo:{p}.1f}, {hi:{p}.1f}]'


def table(s, df, rule, subset, scopes):
    out = ['| 범주 | 이미지 수 | 영역 있는 이미지 | 관측 (%) | 무작위 기대 (%) | 관측 − 기대 (%p) | regular 위치 참고값 (%) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    t = s[(s.rule == rule) & (s.subset == subset)].set_index('scope')
    g = df if subset == 'all' else df[df.false_alarm == (subset == 'false_alarm')]
    for c in scopes:
        if c not in t.index:
            out.append(f'| {c} | 0 | – | – | – | – | – |')
            continue
        r = t.loc[c]
        k = g[g.category.isin(MACRO)] if c == 'macro7' else g[g.category == c]
        name = f'**macro ({r.n_categories}개 범주)**' if c == 'macro7' else c + (' †' if c == 'sheet_metal' else '')
        out.append(f"| {name} | {r.n_images} | {int((k[f'area_{rule}'] > 0).sum())} | {cell(r, 'hit')} | "
                   f"{r['area'] * 100:.1f} | {cell(r, 'diff', True)} | {r['reg_hit'] * 100:.1f} |")
    return '\n'.join(out)


def markdown(s, df, ex):
    m = s[s.scope == 'macro7'].set_index(['rule', 'subset'])
    a, f, n, lo = (m.loc[k] for k in [('main', 'all'), ('main', 'false_alarm'), ('main', 'no_false_alarm'), ('ge1.1', 'all')])
    d7 = df[df.category.isin(MACRO)]
    empty, hits = int((d7.area_main == 0).sum()), d7[d7.hit_main > 0].category.value_counts()
    names = {'main': '**주 정의: ≥ 1.25**', 'ge1.1': '≥ 1.1', 'ge1.5': '≥ 1.5', 'two_sided': '양방향 (≥ 1.25 또는 ≤ 0.8)'}
    sens = ['| 영역 기준 | 관측 (%) | 무작위 기대 (%) | 관측 − 기대 (%p) | 관측 − regular 위치 참고값 (%p) |', '|---|---:|---:|---:|---:|']
    for k, label in names.items():
        r = m.loc[(k, 'all')]
        sens.append(f"| {label} | {cell(r, 'hit')} | {r['area'] * 100:.1f} | {cell(r, 'diff', True)} | {cell(r, 'diff_reg', True)} |")
    picks = ', '.join(f"{r.category} {r.stem}({'안' if r.hit_main == 1 else '밖'})" for r in ex.itertuples())
    return f'''# 탐색 분석 (사전 등록 밖): 최댓값 위치와 스포트라이트 영역 (Figure 1)

**탐색 분석이다. 사전 등록에 없으며 판정에 쓰지 않는다.** 정의는 계산 전에 README에 고정했다(커밋 `cc65f34`).
국소 조명(shift_1~3) 정상 이미지 {len(df)}장(7개 범주 {len(d7)}장 + vial {len(df) - len(d7)}장), 저장된 SuperADD 맵만 사용. 괄호는 scene 단위 부트스트랩 95% CI(B=2000, 시드 20261208).

![Figure 1](figure1.png)

## 해석

- **스포트라이트 영역에 최댓값이 몰린다는 근거는 없다.** 7개 범주 macro 관측 {cell(a, 'hit')}%, 무작위 기대 {a['area'] * 100:.1f}%로 차이는 {cell(a, 'diff', True)}%p이고 CI가 0을 포함한다. 오탐 이미지만 보면 {f['hit'] * 100:.1f}% 대 {f['area'] * 100:.1f}%, 비오탐은 {n['hit'] * 100:.1f}% 대 {n['area'] * 100:.1f}%(5개 범주)이다.
- 영역 안 사례는 can {hits['can']}장과 sheet_metal {hits['sheet_metal']}장뿐이다. 차이의 CI가 0보다 큰 범주는 can뿐인데(regular 위치 참고값은 0%), can은 regular 조명에서도 기준선이 거의 동작하지 않는 범주라 일반화하기 어렵다. 기준 1.1에서는 macro 차이가 {cell(lo, 'diff', True)}%p로 커지지만, regular 맵의 최댓값 위치도 같은 영역에 {lo['reg_hit'] * 100:.1f}% 들어가므로(차이 {cell(lo, 'diff_reg', True)}%p) 조명 때문이라고 보기 어렵다.
- **한계:** 7개 범주 {len(d7)}장 중 {empty}장은 1.25배를 넘는 영역이 아예 없다(fabric, fruit_jelly, rice는 전부). 이 범주의 "0%"는 최댓값이 스포트라이트를 피했다는 뜻이 아니라 이 정의로는 답할 수 없다는 뜻이다. 강한 흐림 때문에 작은 하이라이트도 놓칠 수 있다.

## 전체 (주 정의: 밝기 비율 ≥ 1.25)

{table(s, df, 'main', 'all', ORDER)}

## 오탐 이미지 (점수 ≥ 범주별 FPR@R95 임계값)

{table(s, df, 'main', 'false_alarm', ORDER)}

## 오탐이 아닌 이미지

{table(s, df, 'main', 'no_false_alarm', ORDER)}

can과 wallplugs는 모든 이미지가 오탐이라 이 표의 macro에서 빠진다. 오탐과 비오탐의 macro는 범주 구성이 달라 바로 비교하면 안 된다.

## 민감도 (7개 범주 macro, 전체 이미지)

{chr(10).join(sens)}

## 참고

- **무작위 기대** = 영역의 면적 비율. **regular 위치 참고값** = 같은 scene의 regular 맵 최댓값이 그 영역 안에 있는 비율.
- 관측이 모두 0인 범주의 CI [0.0, 0.0]은 재표집할 변동이 없어서 나온 값이며, 불확실성이 없다는 뜻이 아니다.
- 해당 이미지가 없는 재표집은 그 범주를 빼고 macro를 평균한다(오탐 표의 sheet_metal은 1장, fruit_jelly는 2장).
- † sheet_metal의 shift는 스포트라이트가 아니라 두 번째 링 조명.
- 그림 예시: {picks}. 규칙은 "영역 안 2장, 밖 1장"이었으나 조건을 만족하는 "영역 안" 범주가 can뿐이어서, 남은 자리는 같은 순서로 다음 "영역 밖" 범주에서 골랐다(계산 후 조정).
- 이미지별 값: [figure1_images.csv](figure1_images.csv), 집계: [figure1_summary.csv](figure1_summary.csv), 벡터 그림: [figure1.pdf](figure1.pdf). 그림 속 제품 이미지는 MVTec AD 2 (CC BY-NC-SA 4.0)이다.
- 재현: `python -m eval.spotlight_peak && python scripts/make_figure1.py`
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, default=ROOT / '../analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    args = ap.parse_args()
    set_font()
    df = pd.read_csv(ROOT / 'results/figure1_images.csv')
    s = pd.read_csv(ROOT / 'results/figure1_summary.csv')
    ex = figure(df, s, args)
    (ROOT / 'results/figure1.md').write_text(markdown(s, df, ex))
    print('wrote results/figure1.pdf, .png, .md')


if __name__ == '__main__':
    main()
