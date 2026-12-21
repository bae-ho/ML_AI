"""English Figure 1 for the paper (EXPLORATORY analysis, not pre-registered; say so in the caption).

Same data, region definition and example images as results/figure1.pdf (scripts/make_figure1.py), which is not touched.
5.5 x 3.3 in, Times-like font, greyscale-safe. No title or explanatory text inside: the caption is in the paper.

Usage (repo root): python scripts/make_figure1_en.py   -> results/figure1_en.pdf, results/figure1_en.png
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
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from eval.spotlight_peak import MACRO, RULES, brightness_ratio  # noqa: E402
from make_figure1 import pick_examples  # noqa: E402

DARK, MID = '#333333', '#8c8c8c'
W, H = 5.5, 3.3
EXPECTED = ['can 009_shift_3', 'walnuts 007_shift_1', 'wallplugs 007_shift_1']


def set_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    # TrueType only: OpenType/CFF fonts (Nimbus Roman) are embedded with a font-type mismatch by matplotlib
    font = next(f for f in ['Times New Roman', 'Liberation Serif', 'STIXGeneral'] if f in have)
    plt.rcParams.update({'font.family': font, 'mathtext.fontset': 'stix', 'font.size': 7, 'pdf.fonttype': 42,
                         'axes.linewidth': 0.6, 'hatch.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5})
    return font


def panel_a(fig, ex, args):
    left, gap, w_in, top = 0.36, 0.05, 0.80, 3.02  # inches
    y = top
    for i, r in enumerate(ex.itertuples()):
        d = args.data / r.category / 'test_public/good'
        amap = np.load(args.maps / r.category / 'good' / f'{r.stem}.npy').astype(np.float32)
        h, w = amap.shape
        reg_path, path = d / f'{r.scene:03d}_regular.png', d / f'{r.stem}.png'
        region = RULES['main'](brightness_ratio(path, reg_path, (h, w)))
        h_in = w_in * h / w
        y -= h_in
        for j in range(3):
            ax = fig.add_axes([(left + j * (w_in + gap)) / W, y / H, w_in / W, h_in / H])
            if j < 2:
                img = cv2.imread(str([reg_path, path][j]), cv2.IMREAD_COLOR)
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                ax.imshow(img[..., ::-1])
            else:
                ax.imshow(amap, cmap='gray')
            if j:
                for color, lw in (('black', 1.7), ('white', 0.8)):
                    ax.contour(region.astype(float), [0.5], colors=color, linewidths=lw)
                for color, mew in (('black', 2.0), ('white', 0.9)):
                    ax.plot(r.peak_x, r.peak_y, 'o', ms=5.5, mfc='none', mec=color, mew=mew)
            ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5), xticks=[], yticks=[])
            if i == 0:
                ax.set_title(['Regular image', 'Local-light image', 'Anomaly map'][j], fontsize=7, pad=2.5)
            if j == 0:
                ax.set_ylabel(f"{r.category} {r.stem[:3]}\n({'inside' if r.hit_main == 1 else 'outside'})", fontsize=7, labelpad=2,
                              linespacing=1.0)
        y -= 0.15
    halo = [pe.withStroke(linewidth=2.2, foreground='black')]
    fig.legend(handles=[Line2D([], [], color='white', lw=1.0, path_effects=halo, label='Brightened region (≥1.25× regular)'),
                        Line2D([], [], ls='', marker='o', ms=5, mfc='none', mec='white', mew=1.0,
                               path_effects=[pe.withStroke(linewidth=2.4, foreground='black')], label='Maximum anomaly score')],
               loc='upper left', bbox_to_anchor=(left / W, (y + 0.06) / H), ncol=1, frameon=False, fontsize=7, borderaxespad=0,
               handlelength=1.8, labelspacing=0.35)


def positions():
    x = np.arange(len(MACRO) + 1, dtype=float)
    x[-1] += 0.35
    return x


def style_axis(ax, labels):
    x = positions()
    ax.set_xticks(x, labels, rotation=35, ha='right', rotation_mode='anchor', fontsize=6.5)
    ax.set_xlim(-0.6, x[-1] + 0.6)
    ax.axvline((x[-2] + x[-1]) / 2, color=MID, lw=0.5, ls=':')
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='y', labelsize=6.5)


def errbar(ax, x, v, lo, hi, **k):
    ax.errorbar(x, v, yerr=np.abs(np.stack([v - lo, hi - v])), elinewidth=0.8, capsize=1.6, capthick=0.8, **k)


def panel_b(ax, df, s):
    m = s[(s.rule == 'main') & (s.subset == 'all')].set_index('scope').loc[MACRO + ['macro7']]
    x = positions()
    hit, lo, hi, area = (m[c].to_numpy() * 100 for c in ('hit', 'hit_lo', 'hit_hi', 'area'))
    ax.bar(x - 0.2, hit, 0.36, color=DARK, ec=DARK, lw=0.6, label='Max inside region (%)')
    ax.bar(x + 0.2, area, 0.36, color='white', ec=DARK, hatch='//////', lw=0.6, label='Expected by area (%)')
    errbar(ax, x - 0.2, hit, lo, hi, fmt='none', ecolor=MID)
    for k in np.flatnonzero(hit == 0):
        ax.text(x[k] - 0.2, 1.5, '0', ha='center', va='bottom', fontsize=6)
    labels = []
    for c in MACRO + ['macro7']:
        g = df[df.category.isin(MACRO)] if c == 'macro7' else df[df.category == c]
        labels.append(f"{'Macro' if c == 'macro7' else c} ({int((g.area_main > 0).sum())}/{len(g)})")
    style_axis(ax, labels)
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel('Images / area (%)', fontsize=7, labelpad=2)
    ax.legend(loc='lower right', bbox_to_anchor=(1.02, 0.97), ncol=2, frameon=False, fontsize=6.5, borderaxespad=0,
              handlelength=1.4, handletextpad=0.4, columnspacing=0.9)


def panel_c(ax, z):
    x = positions()
    for table, dx, label, fmt in [('distance', -0.17, 'Local light', dict(fmt='o', ms=3.6, mfc=DARK, mec=DARK, ecolor=DARK)),
                                  ('distance_global', 0.17, 'Global exposure', dict(fmt='s', ms=3.6, mfc='white', mec=DARK, ecolor=MID))]:
        m = z[(z.table == table) & (z.subset == 'all') & (z.measure == 'dist_px')].set_index('scope').loc[MACRO + ['macro']]
        errbar(ax, x + dx, m.value.to_numpy(), m.lo.to_numpy(), m.hi.to_numpy(), label=label, mew=0.8, **fmt)
    style_axis(ax, MACRO + ['Macro'])
    ax.set_ylim(-15, 470)
    ax.set_yticks([0, 200, 400])
    ax.set_ylabel('Distance to regular\nmaximum (map px)', fontsize=7, labelpad=2, linespacing=1.0)
    ax.legend(loc='lower right', bbox_to_anchor=(1.02, 0.97), ncol=2, frameon=False, fontsize=6.5, borderaxespad=0,
              handlelength=1.4, handletextpad=0.4, columnspacing=0.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=Path, default=ROOT / '../analysis_lighting/maps/superadd')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    args = ap.parse_args()
    font = set_style()
    df = pd.read_csv(ROOT / 'results/figure1_images.csv')
    s = pd.read_csv(ROOT / 'results/figure1_summary.csv')
    z = pd.read_csv(ROOT / 'results/figure1_zones_summary.csv')
    ex = pick_examples(df)
    assert [f'{r.category} {r.stem}' for r in ex.itertuples()] == EXPECTED
    fig = plt.figure(figsize=(W, H))
    panel_a(fig, ex, args)
    left, width = 3.38, 2.07
    panel_b(fig.add_axes([left / W, 2.14 / H, width / W, 0.88 / H]), df, s)
    panel_c(fig.add_axes([left / W, 0.62 / H, width / W, 0.88 / H]), z)
    for x, y, t in [(0.03, 3.13, '(a)'), (2.95, 3.13, '(b)'), (2.95, 1.61, '(c)')]:
        fig.text(x / W, y / H, t, fontsize=8, weight='bold')
    fig.text(0.03 / W, 0.05 / H, 'Images: MVTec AD 2 (CC BY-NC-SA 4.0), resized, maps added.', fontsize=5.5, color='#555555')
    fig.savefig(ROOT / 'results/figure1_en.pdf', dpi=600,
                metadata={'CreationDate': None, 'Title': 'Figure 1', 'Subject': 'Exploratory analysis (not pre-registered)'})
    fig.savefig(ROOT / 'results/figure1_en.png', dpi=600)
    print(f'wrote results/figure1_en.pdf / .png ({W} x {H} in, {font})')


if __name__ == '__main__':
    main()
