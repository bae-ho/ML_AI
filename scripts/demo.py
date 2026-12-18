"""Demo: the same good scene under regular vs local lighting, judged with one fixed threshold.

For each pair it shows the input image, the SuperADD anomaly map, the image score (= map maximum) and the fixed
threshold of that category (threshold at recall 0.95 over all its bad test_public images, i.e. the FPR@R95
threshold of eval/). Both images are defect-free, so "score >= threshold" is a false alarm.
The pairs are hand-picked illustrations, not a result; the result is the 7-category macro in results/baseline_table.md.

Usage (from the repo root):
    python scripts/demo.py                      # saved maps -> demo/figures/*.png, scores on the terminal
    python scripts/demo.py --live               # run SuperADD now on the demo images (GPU, weights, memory banks)
    python scripts/demo.py --video              # also build demo/backup_video.mp4 (needs ffmpeg)
    python scripts/demo.py --pairs rice:1:shift_1
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.metrics import threshold_at_recall  # noqa: E402

PAIRS = ['wallplugs:1:shift_2', 'walnuts:1:shift_1', 'walnuts:9:shift_1']
OK, BAD, INK, GREY = '#0072B2', '#D55E00', '#1a1a1a', '#666666'
CREDIT = '이미지: MVTec AD 2 (CC BY-NC-SA 4.0), 크기 조정·맵 추가 · 모델: SuperADD'


def set_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ['Noto Sans CJK KR', 'Noto Sans KR', 'NanumGothic', 'Noto Sans CJK JP', 'Malgun Gothic', 'AppleGothic']:
        if name in have:
            plt.rcParams['font.family'] = name
            break
    else:
        print('warning: no Korean font found, install fonts-noto-cjk', file=sys.stderr)
    plt.rcParams['axes.unicode_minus'] = False


def log(msg):
    print(msg, flush=True)


def verdict_line(cat, stem, score, thr, table):
    return (f"{cat:10s} {stem:14s} score {score:.3f}  threshold {thr:.3f}  -> "
            f"{'불량 판정 (오탐)' if score >= thr else '정상 판정'}   [results table {table:.3f}]")


def live_maps(items, on_map):
    """Run the trained baseline on the demo images; returns {(category, stem): map}.
    on_map(cat, stem, map) is called as soon as each map is ready (prints its score and verdict)."""
    os.environ.setdefault('SUPERADD_CONFIG', str(ROOT / 'configs/superadd_test_public_withgood.json'))
    sys.path[:0] = [str(ROOT / 'superadd/utils'), str(ROOT / 'superadd/tracks/industrial/src')]
    from torchvision import transforms
    from industrial.dataset import MVTecAD2Dataset
    from industrial.model import SuperADD
    from industrial.paths import get_dataset_path, get_model_path
    out, cats = {}, list(dict.fromkeys(c for c, _ in items))
    n = 2 * len(cats)
    for k, cat in enumerate(cats):
        want = {s for c, s in items if c == cat}
        log(f'[{2 * k + 1}/{n}] {cat}: 모델 로딩 중… (DINOv3 가중치와 메모리 뱅크)')
        model = SuperADD.from_disk(get_model_path(cat))
        log(f'[{2 * k + 2}/{n}] {cat}: 추론 중… (사진 {len(want)}장)')
        data = MVTecAD2Dataset(get_dataset_path('mvtec_ad_2'), cat, 'test_public', transform=transforms.ToTensor())
        for i in range(len(data)):
            if len(want) == 0:
                break
            sample = data[i]
            p = Path(sample.image_path)
            if p.parent.name == 'good' and p.stem in want:
                out[cat, p.stem] = model.predict(sample.image)[0].astype(np.float16).astype(np.float32)
                on_map(cat, p.stem, out[cat, p.stem])
                want.discard(p.stem)
        del model
    return out


def load_pairs(args):
    scores = pd.read_csv(ROOT / 'results/superadd_image_scores.csv')
    specs = [(c, int(s), l) for c, s, l in (p.split(':') for p in args.pairs)]
    items = [(c, f'{s:03d}_{x}') for c, s, l in specs for x in ('regular', l)]
    thrs, tables = {}, {}
    for cat in dict.fromkeys(c for c, _, _ in specs):
        d = scores[scores.category == cat]
        thrs[cat] = threshold_at_recall(d[d.label == 'bad'].score.to_numpy(float), 0.95)
        tables[cat] = d[d.label == 'good'].set_index('stem').score.astype(float)
    shown = set()

    def on_map(cat, stem, amap):
        log(verdict_line(cat, stem, float(amap.max()), thrs[cat], tables[cat][stem]))
        shown.add((cat, stem))

    live = live_maps(items, on_map) if args.live else {}
    if args.live:
        log('그림 저장 중…')
    pairs = []
    for cat, scene, light in specs:
        thr = thrs[cat]
        shots = []
        for x in ('regular', light):
            stem = f'{scene:03d}_{x}'
            img = cv2.imread(str(args.data / cat / 'test_public/good' / f'{stem}.png'))
            if img is None:
                sys.exit(f'image not found: {args.data / cat}/test_public/good/{stem}.png (see README, 데이터와 가중치)')
            f = args.maps / cat / 'good' / f'{stem}.npy'
            if not args.live and not f.exists():
                sys.exit(f'map not found: {f}\nextract it with scripts/extract_superadd.py, or use --live')
            amap = live[cat, stem] if args.live else np.load(f).astype(np.float32)
            score = float(amap.max())
            shots.append(dict(lighting=x, img=cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), amap.shape[::-1], interpolation=cv2.INTER_AREA),
                              map=amap, score=score, flagged=score >= thr))
            if (cat, stem) not in shown:  # saved maps: print here; live: printed as soon as inferred
                log(verdict_line(cat, stem, score, thr, tables[cat][stem]))
        pairs.append(dict(cat=cat, scene=scene, light=light, thr=thr, shots=shots))
    return pairs


def name(x):
    return 'regular 조명' if x == 'regular' else f'국소 조명 ({x})'


def draw_image(ax, s):
    ax.imshow(s['img']); ax.set_xticks([]); ax.set_yticks([])


def draw_map(ax, p, s):
    vmax = max(q['map'].max() for q in p['shots'])  # same colour scale inside a pair
    im = ax.imshow(s['map'], cmap='inferno', vmin=0.2, vmax=vmax)
    if s['flagged']:
        ax.contour(s['map'] >= p['thr'], levels=[0.5], colors='#00E5FF', linewidths=1.6)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def draw_score(ax, p, s, fs=17):
    color, top = (BAD if s['flagged'] else OK), 1.3
    ax.barh([0], [s['score']], color=color, height=0.5)
    ax.plot([p['thr']] * 2, [-0.45, 0.55], color=INK, lw=2.5, ls='--')
    ax.text(p['thr'], 0.62, f"고정 임계값 {p['thr']:.3f}", ha='center', va='bottom', fontsize=fs, color=INK)
    ax.text(0.03, 0, f"점수 {s['score']:.3f}", ha='left', va='center', fontsize=fs + 3, color='white', weight='bold')
    ax.text(0.0, -0.62, ('점수 ≥ 임계값 → 불량 판정 (오탐)' if s['flagged'] else '점수 < 임계값 → 정상 판정'),
            ha='left', va='top', fontsize=fs + 3, color=color, weight='bold')
    ax.set_xlim(0, top); ax.set_ylim(-1.3, 1.1); ax.axis('off')


def pair_figure(p, path):
    fig = plt.figure(figsize=(16, 9.6), dpi=120, facecolor='white')
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], left=0.06, right=0.98, top=0.85, bottom=0.06, wspace=0.07, hspace=0.08)
    fig.text(0.06, 0.945, f"{p['cat']} scene {p['scene']:03d}: 같은 정상 제품, 조명만 다름", fontsize=24, weight='bold', color=INK)
    for i, s in enumerate(p['shots']):
        a, b, c = (fig.add_subplot(gs[i, j]) for j in range(3))
        draw_image(a, s); draw_map(b, p, s); draw_score(c, p, s)
        a.set_ylabel(name(s['lighting']), fontsize=18, weight='bold')
        if i == 0:
            a.set_title('원본 (결함 없음)', fontsize=18); b.set_title('anomaly map', fontsize=18)
            c.set_title('이미지 점수 = 맵 최댓값', fontsize=18)
    fig.text(0.06, 0.025, '임계값: 이 범주 불량 이미지 전체의 recall 0.95 (FPR@R95). 청록 선: 임계값 이상 영역. 두 맵의 색 범위는 같음. 설명용으로 고른 사례.',
             fontsize=12, color=GREY)
    fig.text(0.06, 0.005, CREDIT, fontsize=10, color=GREY)
    fig.savefig(path); plt.close(fig)


# ---- backup video: still scenes with burnt-in subtitles ----

def canvas(title, caption):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor='white')
    fig.text(0.05, 0.925, title, fontsize=34, weight='bold', color=INK)
    bar = fig.add_axes([0, 0, 1, 0.13]); bar.set_facecolor(INK); bar.set_xticks([]); bar.set_yticks([])
    bar.text(0.5, 0.5, caption, ha='center', va='center', color='white', fontsize=27, transform=bar.transAxes)
    fig.text(0.98, 0.14, CREDIT, fontsize=11, color=GREY, ha='right')
    return fig


def text_scene(title, lines, caption):
    fig = canvas(title, caption)
    for i, (t, c) in enumerate(lines):
        fig.text(0.08, 0.77 - i * 0.115, t, fontsize=28, color=c)
    return fig


def shot_scene(p, s, caption):
    fig = canvas(f"{p['cat']} scene {p['scene']:03d} · {name(s['lighting'])}", caption)
    a = fig.add_axes([0.04, 0.33, 0.44, 0.53]); b = fig.add_axes([0.50, 0.33, 0.44, 0.53])
    draw_image(a, s); a.set_title('원본 (결함 없음)', fontsize=22)
    im = draw_map(b, p, s); b.set_title('anomaly map' + (' (청록 선: 임계값 이상)' if s['flagged'] else ''), fontsize=22)
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.36, 0.012, 0.47])); cb.ax.tick_params(labelsize=14)
    draw_score(fig.add_axes([0.2, 0.155, 0.6, 0.17]), p, s, fs=19)
    return fig


def compare_scene(p, caption):
    fig = canvas(f"{p['cat']} scene {p['scene']:03d} · 나란히 비교", caption)
    for i, s in enumerate(p['shots']):
        x = 0.03 + i * 0.49
        a = fig.add_axes([x, 0.5, 0.22, 0.34]); b = fig.add_axes([x + 0.225, 0.5, 0.22, 0.34])
        draw_image(a, s); draw_map(b, p, s)
        fig.text(x + 0.2225, 0.86, name(s['lighting']), fontsize=24, weight='bold', ha='center', color=INK)
        draw_score(fig.add_axes([x + 0.01, 0.18, 0.43, 0.27]), p, s, fs=20)
    return fig


def result_rows():
    """Headline numbers, read from results/ so that the video cannot drift from the tables."""
    b = pd.read_csv(ROOT / 'results/compare_spotlightaug.csv')
    b = b[b.scope == 'macro_excl_vial'].set_index('condition').fpr_r95_base * 100
    return b['regular'], b['spotlight'], pd.read_csv(ROOT / 'results/verdict_table.csv')


def video(pairs, path):
    reg, sp, v = result_rows()
    scenes = [
        (8, text_scene('Under the Spotlight: 시연 백업 영상', [
            ('국소 조명에서 SuperADD의 오탐을 확인한다', INK),
            ('데이터: MVTec AD 2 test_public 정상 이미지', GREY),
            ('저장된 추론 결과로 만든 영상', GREY)], '같은 정상 제품도 조명이 바뀌면 불량으로 판정될 수 있습니다')),
        (13, text_scene('판정 방법', [
            ('1. 이미지 점수 = anomaly map의 최댓값', INK),
            ('2. 임계값 = 그 범주 불량 이미지의 95%를 검출하는 값 (FPR@R95)', INK),
            ('3. 점수 ≥ 임계값이면 불량 판정', INK),
            ('4. 범주마다 임계값은 하나, 모든 조명에 똑같이 적용', INK)], '임계값은 고정하고 조명만 바꿔 비교합니다'))]
    for p in pairs:
        r, l = p['shots']
        verdict = lambda s: '불량으로 잘못 판정(오탐)' if s['flagged'] else '정상으로 판정'
        scenes += [
            (9, shot_scene(p, r, f"{name('regular')}: 점수 {r['score']:.3f}, {verdict(r)}합니다")),
            (11, shot_scene(p, l, f"{name(l['lighting'])}: 점수 {l['score']:.3f}, {verdict(l)}합니다")),
            (9, compare_scene(p, f"제품과 임계값은 같고 조명만 다릅니다: 점수 {r['score']:.3f} → {l['score']:.3f}"))]
    scenes += [
        (14, text_scene('전체 결과: 사례가 아닌 평균', [
            (f'정상 이미지 오탐률 FPR@R95 (7개 범주 macro, vial 제외)', INK),
            (f'regular 조명   {reg:.1f}%', OK), (f'국소 조명   {sp:.1f}%   ({sp - reg:+.1f}%p)', BAD),
            ('앞의 장면은 설명용으로 고른 사례이며, regular에서도 오탐은 있다', GREY)],
            '국소 조명에서 오탐률이 평균적으로 더 높습니다')),
        (15, text_scene('시도한 방법의 국소 조명 ΔFPR@R95 (목표 −10%p 이하)', [
            (f'{x.label}:  {x.d_spotlight_fpr_r95 * 100:+.1f}%p  '
             f'[{x.d_spotlight_fpr_r95_lo * 100:+.1f}, {x.d_spotlight_fpr_r95_hi * 100:+.1f}]', INK) for x in v.itertuples()]
            + [('괄호는 95% 부트스트랩 CI', GREY)],
            '목표를 달성한 방법이 없어, 사전 등록대로 분석 논문으로 전환합니다' if not v.fpr_goal_met.any() else '판정은 results/verdict_table.md 참고'))]
    total = sum(t for t, _ in scenes)
    assert total <= 180, f'video is {total}s, limit is 180s'
    if not shutil.which('ffmpeg'):
        sys.exit('ffmpeg not found')
    with tempfile.TemporaryDirectory() as tmp:
        lst = []
        for i, (t, fig) in enumerate(scenes):
            f = Path(tmp) / f'{i:02d}.png'
            fig.savefig(f, dpi=100); plt.close(fig)
            lst.append(f"file '{f}'\nduration {t}")
        lst.append(f"file '{f}'")  # concat demuxer needs the last file repeated
        (Path(tmp) / 'list.txt').write_text('\n'.join(lst) + '\n')
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', str(Path(tmp) / 'list.txt'),
                        '-vf', 'fps=25,format=yuv420p', '-t', str(total), '-c:v', 'libx264', '-crf', '20',
                        '-movflags', '+faststart', str(path)], check=True)
    print(f'wrote {path} ({total}s, {len(scenes)} scenes)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs', nargs='+', default=PAIRS, metavar='CATEGORY:SCENE:LIGHTING')
    ap.add_argument('--live', action='store_true', help='run the model instead of reading saved maps')
    ap.add_argument('--video', action='store_true', help='also build the backup video')
    ap.add_argument('--maps', type=Path, default=ROOT / 'superadd/outputs/maps_split')
    ap.add_argument('--data', type=Path, default=ROOT / 'superadd/data/mvtec_ad_2')
    ap.add_argument('--out', type=Path, default=ROOT / 'demo')
    args = ap.parse_args()
    set_font()
    pairs = load_pairs(args)
    (args.out / 'figures').mkdir(parents=True, exist_ok=True)
    for p in pairs:
        f = args.out / 'figures' / f"{p['cat']}_{p['scene']:03d}_regular_vs_{p['light']}.png"
        pair_figure(p, f)
        log(f'wrote {f}')
    if args.video:
        video(pairs, args.out / 'backup_video.mp4')


if __name__ == '__main__':
    main()
