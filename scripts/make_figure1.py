"""EXPLORATORY (not pre-registered) Figure 1 and results/figure1.md, from the output of eval.spotlight_peak.

Usage (repo root): python -m eval.spotlight_peak && python -m eval.spotlight_zones && python scripts/make_figure1.py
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
        fig.savefig(ROOT / f'results/figure1.{ext}', dpi=300, metadata={'CreationDate': None} if ext == 'pdf' else None)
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


ZONE = {'inside': '영역 안', 'band': '경계 띠', 'outside': '그 밖'}


def zcell(z, table, subset, scope, m, nd=1, scale=100, signed=False):
    r = z[(z.table == table) & (z.subset == subset) & (z.scope == scope) & (z.measure == m)].iloc[0]
    v, lo, hi = (round(x * scale, nd) + 0.0 for x in (r.value, r.lo, r.hi))
    p = '+' if signed else ''
    return f'{v:{p}.{nd}f} [{lo:{p}.{nd}f}, {hi:{p}.{nd}f}]'


def zval(z, table, subset, scope, m, nd=1, scale=100):
    r = z[(z.table == table) & (z.subset == subset) & (z.scope == scope) & (z.measure == m)].iloc[0]
    return f'{round(r.value * scale, nd) + 0.0:.{nd}f}'


def zone_table(z, zi, subset, n=16):
    """Observed / expected share of the three zones; images without a region only counted."""
    g = zi[zi.lighting.str.startswith('shift')]
    g = g if subset == 'all' else g[g.false_alarm == (subset == 'false_alarm')]
    out = ['| 범주 | 전체 이미지 | 영역 없음 | 영역 있음 | ' + ' | '.join(f'{v}: 관측 / 기대 (%)' for v in ZONE.values()) + ' |',
           '|---|---:|---:|---:|---:|---:|---:|']
    have = z[(z.table == 'zones') & (z.subset == subset)]
    for c in MACRO + ['macro', 'vial']:
        k = g[g.category.isin(MACRO)] if c == 'macro' else g[g.category == c]
        n1 = int(k.has_region.sum())
        cells = ['–'] * 3
        if (have.scope == c).any():
            cells = [f"{zcell(z, 'zones', subset, c, f'{q}_{n}')} / {zval(z, 'zones', subset, c, f'area_{q}_{n}')}" for q in ZONE]
        cats = int(have[have.scope == c].n_categories.iloc[0]) if (have.scope == c).any() else 0
        name = f'**macro ({cats}개 범주)**' if c == 'macro' else c + (' †' if c == 'sheet_metal' else '')
        out.append(f'| {name} | {len(k)} | {len(k) - n1} | {n1} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def distance_table(z, table, subset):
    out = ['| 범주 | n | 거리 중앙값 (맵 px) | 무작위 위치 거리 (px) | 16 px 이내 (%) | 무작위 기대 (%) | regular 맵에서의 백분위 (중앙값) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    t = z[(z.table == table) & (z.subset == subset)]
    for c in MACRO + ['macro', 'vial']:
        k = t[t.scope == c]
        if k.empty:
            out.append(f'| {c} | 0 | – | – | – | – | – |')
            continue
        a = (z, table, subset, c)
        name = f'**macro ({k.n_categories.iloc[0]}개 범주)**' if c == 'macro' else c + (' †' if c == 'sheet_metal' else '')
        out.append(f"| {name} | {k.n_images.iloc[0]} | {zcell(*a, 'dist_px', scale=1)} | {zval(*a, 'random_dist_px', scale=1)} | "
                   f"{zcell(*a, 'near')} | {zval(*a, 'random_near')} | {zcell(*a, 'reg_percentile', scale=1)} |")
    return '\n'.join(out)


def zone_sensitivity(z):
    out = ['| N (맵 px) | ' + ' | '.join(f'{v}: 관측 / 기대 (%)' for v in ZONE.values()) + ' | 경계 띠 관측 − 기대 (%p) |', '|---:|---:|---:|---:|---:|']
    for n in (8, 16, 32):
        a = (z, 'zones', 'all', 'macro')
        out.append(f"| {n}{' (주)' if n == 16 else ''} | " + ' | '.join(f"{zcell(*a, f'{q}_{n}')} / {zval(*a, f'area_{q}_{n}')}" for q in ZONE)
                   + f" | {zcell(*a, f'diff_band_{n}', signed=True)} |")
    return '\n'.join(out)


def markdown(s, df, ex, z, zi):
    m = s[s.scope == 'macro7'].set_index(['rule', 'subset'])
    a, f, n, lo = (m.loc[k] for k in [('main', 'all'), ('main', 'false_alarm'), ('main', 'no_false_alarm'), ('ge1.1', 'all')])
    d7 = df[df.category.isin(MACRO)]
    empty, hits = int((d7.area_main == 0).sum()), d7[d7.hit_main > 0].category.value_counts()
    names = {'main': '**주 정의: ≥ 1.25**', 'ge1.1': '≥ 1.1', 'ge1.5': '≥ 1.5', 'two_sided': '양방향 (≥ 1.25 또는 ≤ 0.8)'}
    sens = ['| 영역 기준 | 관측 (%) | 무작위 기대 (%) | 관측 − 기대 (%p) | 관측 − regular 위치 참고값 (%p) |', '|---|---:|---:|---:|---:|']
    for k, label in names.items():
        r = m.loc[(k, 'all')]
        sens.append(f"| {label} | {cell(r, 'hit')} | {r['area'] * 100:.1f} | {cell(r, 'diff', True)} | {cell(r, 'diff_reg', True)} |")
    zm, zc = (z, 'zones', 'all', 'macro'), (z, 'zones', 'all', 'can')
    dm, gm, gap = (z, 'distance', 'all', 'macro'), (z, 'distance_global', 'all', 'macro'), (z, 'distance_gap', 'all', 'macro')
    zd = lambda c: (z, 'distance', 'all', c)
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

# 보강 (탐색 분석): 영역 안 / 경계 띠 / 그 밖, 그리고 regular 최댓값과의 거리

정의는 계산 전에 README에 고정했다(커밋 `d91fe08`). 다만 위의 결과는 이미 본 뒤에 정한 분석이다. 영역 정의(1.25배)는 그대로이고, 경계 띠는 영역 바깥 **N = 16 맵 픽셀**(원본 64 px, 흐림의 1σ) 이내다.

- **최댓값은 대부분 영역 안도 경계도 아닌 다른 곳에 있다.** 영역이 있는 71장(4개 범주 macro)에서 영역 안 {zval(*zm, 'inside_16')}%(기대 {zval(*zm, 'area_inside_16')}%), 경계 띠 {zval(*zm, 'band_16')}%(기대 {zval(*zm, 'area_band_16')}%), 그 밖 {zval(*zm, 'outside_16')}%(기대 {zval(*zm, 'area_outside_16')}%). 세 구역 모두 기대와의 차이의 CI가 0을 포함한다. can만 영역 안이 기대보다 많고({zcell(*zc, 'diff_inside_16', signed=True)}%p), 경계 띠에 몰리는 범주는 없다.
- **국소 조명에서는 최댓값의 위치가 옮겨 간다.** regular 최댓값과의 거리 중앙값은 국소 조명 {zcell(*dm, 'dist_px', scale=1)}px, 전역 노출 {zcell(*gm, 'dist_px', scale=1)}px이고, 차이는 {zcell(*gap, 'dist_px', scale=1, signed=True)}px이다. 16 px 이내에 머문 비율은 {zval(*dm, 'near')}% 대 {zval(*gm, 'near')}%(차이 {zcell(*gap, 'near', signed=True)}%p)이다.
- **범주가 둘로 나뉜다.** can, wallplugs, walnuts에서는 국소 조명 최댓값이 regular 맵에서 평범하던 곳(백분위 중앙값 {zval(*zd('walnuts'), 'reg_percentile', 0, 1)}~{zval(*zd('wallplugs'), 'reg_percentile', 0, 1)})에 새로 생긴다. fabric, fruit_jelly, rice, sheet_metal에서는 원래도 높던 곳(백분위 약 100)에 남는다. 즉 전자의 오탐은 "원래 튀던 곳"으로 설명되지 않는다. 새 위치는 대체로 1.25배 이상 밝아진 곳도 아니므로, 그 원인(그림자, 대비 변화 등)은 이 분석으로 알 수 없다.
- **한계:** 영역이 있는 이미지는 4개 범주 71장뿐이고, 오탐이 아니면서 영역이 있는 이미지는 sheet_metal 11장뿐이라 오탐/비오탐의 구역 비교는 할 수 없다. 오탐 표의 경계 띠 macro 27.4%는 sheet_metal 1장이 만든 값이다.

## 세 구역 (영역이 있는 이미지만, N = 16)

{zone_table(z, zi, 'all')}

macro는 영역이 있는 이미지가 하나라도 있는 범주의 평균이다. 위쪽 표(영역 없는 이미지를 0%로 포함)와 분모가 다르므로 "영역 안" 수치도 다르다.

### 오탐 이미지

{zone_table(z, zi, 'false_alarm')}

### 오탐이 아닌 이미지

{zone_table(z, zi, 'no_false_alarm')}

### N에 대한 민감도 (macro)

{zone_sensitivity(z)}

## regular 최댓값과 국소 조명 최댓값의 거리 (모든 이미지)

{distance_table(z, 'distance', 'all')}

백분위 = 국소 조명 최댓값 위치에서 regular 맵 값이 그 맵에서 차지하는 순위(100 = regular에서도 가장 높은 곳).

### 비교: regular 최댓값과 전역 노출(over/underexposed) 최댓값의 거리

{distance_table(z, 'distance_global', 'all')}

### 오탐 이미지

{distance_table(z, 'distance', 'false_alarm')}

### 오탐이 아닌 이미지

{distance_table(z, 'distance', 'no_false_alarm')}

## 참고

- **무작위 기대** = 영역의 면적 비율. **regular 위치 참고값** = 같은 scene의 regular 맵 최댓값이 그 영역 안에 있는 비율.
- 관측이 모두 0인 범주의 CI [0.0, 0.0]은 재표집할 변동이 없어서 나온 값이며, 불확실성이 없다는 뜻이 아니다.
- 해당 이미지가 없는 재표집은 그 범주를 빼고 macro를 평균한다(오탐 표의 sheet_metal은 1장, fruit_jelly는 2장).
- † sheet_metal의 shift는 스포트라이트가 아니라 두 번째 링 조명.
- 그림 예시: {picks}. 규칙은 "영역 안 2장, 밖 1장"이었으나 조건을 만족하는 "영역 안" 범주가 can뿐이어서, 남은 자리는 같은 순서로 다음 "영역 밖" 범주에서 골랐다(계산 후 조정).
- 이미지별 값: [figure1_images.csv](figure1_images.csv), 집계: [figure1_summary.csv](figure1_summary.csv), 보강: [figure1_zones_images.csv](figure1_zones_images.csv), [figure1_zones_summary.csv](figure1_zones_summary.csv), 벡터 그림: [figure1.pdf](figure1.pdf). 그림 속 제품 이미지는 MVTec AD 2 (CC BY-NC-SA 4.0)이다.
- 재현: `python -m eval.spotlight_peak && python -m eval.spotlight_zones && python scripts/make_figure1.py`
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, default=ROOT / '../analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    args = ap.parse_args()
    set_font()
    df = pd.read_csv(ROOT / 'results/figure1_images.csv')
    s = pd.read_csv(ROOT / 'results/figure1_summary.csv')
    z = pd.read_csv(ROOT / 'results/figure1_zones_summary.csv')
    zi = pd.read_csv(ROOT / 'results/figure1_zones_images.csv')
    ex = figure(df, s, args)
    (ROOT / 'results/figure1.md').write_text(markdown(s, df, ex, z, zi))
    print('wrote results/figure1.pdf, .png, .md')


if __name__ == '__main__':
    main()
