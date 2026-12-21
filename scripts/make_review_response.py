"""EXPLORATORY (review response): results/review_response.md and results/review_response_recall_curve.png.

Usage (repo root): python scripts/make_review_response.py     (under a minute; numpy, pandas, scipy, matplotlib, torch, cv2)
Needs only files in results/; torch is used to replay the sampled augmentation strengths (no image, no model).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from demo import set_font  # noqa: E402
from eval import review_response as rr  # noqa: E402
from eval.review_response import B, CATS, CURVE, M6, M7, N_SPLIT, R, RULES, SEED, SEED2, THRESHOLD_TXT  # noqa: E402

NAMES = {'regular': 'regular', 'overexposed': 'overexposed', 'underexposed': 'underexposed', 'shift_1': 'shift_1',
         'shift_2': 'shift_2 (6개 범주)', 'shift_3': 'shift_3 (6개 범주)', 'global_exposure': '**전역 노출 그룹**',
         'spotlight': '**국소 조명 그룹**'}
CONDS = list(NAMES)
SETS = {'7개 범주': M7, '6개 범주': M6}
S, G, REG = 'spotlight', 'global_exposure', 'regular'


class Tab:
    def __init__(self, o):
        self.P, self.B = o['point'], o['boot']

    def v(self, cats, f):
        """value, lo, hi in percent"""
        b = np.mean([f(self.B[c]) for c in cats], axis=0) * 100
        return np.mean([f(self.P[c]) for c in cats]) * 100, *np.percentile(b, [2.5, 97.5])

    def s(self, cats, f, signed=False):
        return fmt(self.v(cats, f), signed)

    def cell(self, cats, tag, g, m='fpr'):
        return self.s([c for c in cats if (tag, g, m) in self.P[c]], lambda p: p[tag, g, m])

    def d(self, cats, tag, x, y, m='fpr'):
        return self.s(cats, lambda p: p[tag, x, m] - p[tag, y, m], True)


def fmt(t, signed=False, nd=1):
    p = '+' if signed else ''
    v, lo, hi = (f'{x if abs(x) >= 0.5 * 10 ** -nd else 0.0:{p}.{nd}f}' for x in t)  # no "-0.0"
    return f'{v} [{lo}, {hi}]'


def table(head, rows, left=1):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * left + '---:|' * (len(head) - left)]
    return '\n'.join(out + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])


def figure(t):
    set_font()
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#9c9c9c'})
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for g, name, col, ls, mk in ((S, '국소 조명', '#f47230', '-', 'o'), (REG, 'regular', '#257de0', '--', 's')):
        a = np.array([t.v(M7, lambda p, r=r: p[f'curve{r:.2f}', g, 'fpr']) for r in CURVE])
        ax.fill_between(CURVE, a[:, 1], a[:, 2], color=col, alpha=0.15, lw=0)
        ax.plot(CURVE, a[:, 0], color=col, ls=ls, lw=2, marker=mk, ms=4, mec='white', mew=0.6, label=name)
        ax.annotate(name, (0.99, a[-1, 0]), xytext=(7, 0), textcoords='offset points', va='center', color='#1a1a1a')
    ax.axvline(0.95, color='#666666', lw=0.8, ls=':')
    ax.text(0.9485, 3, '주 지표 (0.95)', ha='right', color='#666666', fontsize=8)
    ax.set(xlim=(0.795, 0.995), ylim=(0, 100), xlabel='목표 recall (범주마다 불량 이미지 전체, 임계값 공통)', ylabel='정상 이미지 오탐지율 FPR (%)',
           title='탐색 분석(리뷰 대응): 목표 recall별 FPR, 7개 범주 macro, 띠 = 95% CI')
    ax.set_xticks([0.80, 0.85, 0.90, 0.95, 0.99], ['0.80', '0.85', '0.90', '0.95', '0.99'])
    ax.title.set_fontsize(9)
    ax.grid(axis='y', color='#e5e5e5', lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', frameon=False)
    fig.subplots_adjust(right=0.86, left=0.1, bottom=0.13, top=0.92)
    fig.savefig(R / 'review_response_recall_curve.png', dpi=200)


def sec1(t, o):
    info = o['info']
    rec = [[NAMES[g], t.cell(M7, 'max', g, 'recall')] + [f"{t.P[c]['max', g, 'recall'] * 100:.1f}" if ('max', g, 'fpr') in t.P[c] else '–' for c in M7 + ['vial']]
           for g in CONDS]
    thr = [[c, i['n_bad'], i['k'], f"{i['detected'] / i['n_bad'] * 100:.1f}", i['at_threshold'], f"{i['threshold']:.4f}"] for c, i in info.items()]
    boots = []
    for tag, name in (('max', '(가) 임계값 재적합 (기존 표와 같은 난수)'), ('seed2', f'(나) 임계값 재적합, 새 시드 {SEED2}'), ('fixed', '(다) 임계값 고정')):
        for n, cs in SETS.items():
            boots.append([name, n, t.d(cs, tag, S, REG), t.d(cs, tag, G, REG), t.d(cs, tag, S, G)])
    cur = [[f'{r:.2f}', t.s(M7, lambda p: p[f'curve{r:.2f}', 'all', 'recall']).split(' ')[0], t.s(M7, lambda p: p[f'curve{r:.2f}', REG, 'fpr']),
            t.s(M7, lambda p: p[f'curve{r:.2f}', S, 'fpr']), t.s(M7, lambda p: p[f'curve{r:.2f}', S, 'fpr'] - p[f'curve{r:.2f}', REG, 'fpr'], True)] for r in (0.90, 0.95, 0.99)]
    gaps = [t.v(M7, lambda p, r=r: p[f'curve{r:.2f}', S, 'fpr'] - p[f'curve{r:.2f}', REG, 'fpr']) for r in CURVE]
    assert all(g[1] > 0 for g in gaps)
    return f'''## 1. 임계값과 recall

### 1.1 공통 임계값에서 실제로 달성한 recall (%)

{table(['조건', '7개 범주 macro', *M7, 'vial'], rec)}

vial 열의 국소 조명 그룹은 shift_4까지 포함한다. 조건마다 불량이 범주당 15장이라 한 장이 6.7%p다.

**같은 임계값이라도 달성 recall은 조명마다 다르다.** regular는 {t.cell(M7, 'max', REG, 'recall').split(' ')[0]}%, 국소 조명은 {t.cell(M7, 'max', S, 'recall').split(' ')[0]}%로 차이는 {t.d(M7, 'max', S, REG, 'recall')}%p다. 국소 조명에서는 정상과 불량의 점수가 함께 올라가 오탐과 검출이 같이 는다. 따라서 ΔFPR@R95는 "공통 임계값을 쓸 때 늘어나는 오탐"이지, 같은 recall로 맞춘 비교가 아니다.

### 1.2 R95 임계값 계산 방식

범주마다 모든 조명의 불량 이미지 점수 n개를 큰 순서로 늘어놓고, **k = ceil(0.95·n)번째로 큰 점수를 그대로 임계값**으로 쓴다(보간하는 분위수가 아니라 순서통계량이다. 부동소수 오차를 막으려고 ceil 안에서 1e-9를 뺀다). 점수가 임계값 **이상**(≥)이면 불량으로 판정하므로, recall ≥ 0.95를 만족하는 가장 큰 임계값이다. 임계값과 같은 점수는 불량이든 정상이든 모두 검출로 세므로, 동점이 있으면 recall이 k/n보다 커질 수 있다. 원자료에서는 임계값과 같은 불량 점수가 범주마다 1개뿐이어서 해당이 없고, scene을 복원추출하는 부트스트랩에서는 생긴다. 불량 수가 적으면 k/n이 0.95보다 크게 올림된다. n = 90이면 86/90 = 95.6%, n = 60이면 57/60 = 95.0%, n = 105면 100/105 = 95.2%다. 조건 하나의 불량 15장만 쓰면 ceil(14.25) = 15, 즉 recall 1.0이 된다. 목표 0.99는 n = 60, 90에서 k = n이므로 실제로는 recall 1.0이다. 코드: `eval/metrics.py`의 `threshold_at_recall`.

{table(['범주', '불량 n', 'k', '달성 recall (%)', '임계값과 같은 불량 점수', '임계값'], thr)}

### 1.3 부트스트랩의 임계값 처리와 ΔFPR@R95 (%p)

**기존 표(`baseline_table`, `same_category`, `compare_*`)의 CI는 처음부터 매 반복 임계값을 재적합했다.** 그룹과 Δ는 (범주, 라벨) 안에서 정상 scene과 불량 scene을 각각 복원추출하고, 뽑힌 불량으로 임계값을 다시 정한다. 정상 scene과 불량 scene은 서로 다른 제품이므로 따로 뽑는다. 임계값을 고정한 것은 Figure 1 분석뿐이다. 요청한 버전이 기존 방식과 같아서, 재현 확인(가), 다른 시드(나), 임계값 고정(다)을 나란히 둔다. (가)는 `baseline_table.csv`의 값, CI와 일치한다(코드에서 확인).

{table(['방식', '범주', '국소 − regular', '전역 노출 − regular', '국소 − 전역 노출'], boots, 2)}

국소 − regular와 국소 − 전역 노출의 CI는 재적합하면 두 범주 묶음 모두 0보다 크다. 임계값을 고정하면 7개 범주의 국소 − 전역 노출만 0을 약간 포함한다. 임계값을 재적합하면 점추정이 CI 한쪽에 치우칠 수 있다. 복원추출하면 불량의 하위 꼬리가 바뀌어 임계값이 비대칭으로 움직이기 때문이다.

### 1.4 recall 0.80~0.99에서의 FPR

![recall별 FPR](review_response_recall_curve.png)

{table(['목표 recall', '달성 recall (%)', 'regular FPR (%)', '국소 조명 FPR (%)', '차이 (%p)'], cur)}

20개 지점 모두에서 국소 조명의 FPR이 높고 차이의 CI(지점별, 다중 비교 보정 없음)가 0보다 크다. 차이는 {min(g[0] for g in gaps):+.1f}~{max(g[0] for g in gaps):+.1f}%p이고 낮은 recall에서 더 크다. 0.95라는 지점을 골라서 생긴 결과가 아니다.
'''


def sec2(t):
    lab = {'max': '최댓값 (기준)', 'top0.1pct': '상위 0.1% 평균', 'top1pct': '상위 1% 평균'}
    rows = []
    for n, cs in SETS.items():
        for k, name in lab.items():
            dd = '–' if k == 'max' else t.s(cs, lambda p: p[k, S, 'fpr'] - p[k, REG, 'fpr'] - p['max', S, 'fpr'] + p['max', REG, 'fpr'], True)
            rows.append([n, name, t.cell(cs, k, REG), t.cell(cs, k, S), f'**{t.d(cs, k, S, REG)}**', t.d(cs, k, S, REG, 'auroc'), dd])
    cat = [[name] + [f"{(t.P[c][k, S, 'fpr'] - t.P[c][k, REG, 'fpr']) * 100 + 0.0:+.1f}" for c in M7 + ['vial']] for k, name in lab.items()]
    return f'''## 2. 집계 방식 대조 (리뷰의 핵심 요청)

같은 맵(재추론 없음)에서 이미지 점수만 바꾸고, R95 임계값은 집계 방식마다 다시 정했다.

{table(['범주', '이미지 점수', 'regular FPR@R95 (%)', '국소 조명 FPR@R95 (%)', 'ΔFPR@R95 (%p)', 'ΔAUROC (%p)', 'ΔFPR의 최댓값 대비 차이 (%p, paired)'], rows, 2)}

범주별 국소 − regular ΔFPR@R95 (%p):

{table(['이미지 점수', *M7, 'vial'], cat)}

- **국소 조명에서 오탐이 느는 것은 최댓값 집계 때문이 아니다.** 상위 픽셀 평균으로 바꿔도 ΔFPR@R95의 CI가 모두 0보다 크고, 점추정은 오히려 더 크다. 다만 최댓값과의 차이는 CI가 0을 포함하므로 "더 나빠진다"고 말할 수는 없다.
- **"AUROC는 유지된다"는 집계 방식에 따라 달라진다.** 상위 0.1% 평균에서는 ΔAUROC의 CI가 0보다 작다(7개 범주 {t.d(M7, 'top0.1pct', S, REG, 'auroc')}, 6개 범주 {t.d(M6, 'top0.1pct', S, REG, 'auroc')}). 최댓값과 상위 1%에서는 0을 포함한다. 최댓값에서도 CI가 넓으므로 "AUROC 하락을 확인하지 못했다"로 쓰는 것이 정확하다.
- 상위 픽셀 평균은 FPR 자체를 낮추지 못했다. 상위 1% 평균은 국소 조명 FPR이 {t.cell(M7, 'top1pct', S)}%다. 작은 결함이 평균에 묻히기 때문일 수 있다(직접 확인하지는 않았다).
- fruit_jelly는 상위 0.1%와 1% 모두에서 차이가 0이다(shift_1 정상 5장뿐).
'''


def sec3(t, o):
    a = [[NAMES[g], t.cell(M7, 'px', g), t.cell(M7, 'px', g, 'recall'), t.cell(M7, 'post', g), t.cell(M7, 'post', g, 'recall')] for g in CONDS]
    ad = [[n, name, t.d(cs, k, S, REG), t.d(cs, k, S, REG, 'recall'), t.d(cs, k, G, REG), t.d(cs, k, S, G)]
          for n, cs in {**SETS, '8개 범주': CATS}.items() for k, name in (('px', '최댓값 > 임계값'), ('post', '후처리 뒤 픽셀이 남음'))]
    f = lambda c, k, g, m: f'{t.P[c][k, g, m] * 100:.1f}'
    ac = [[c, f'{THRESHOLD_TXT[c]:.4f}', f"{o['info'][c]['threshold']:.4f}"] + [f(c, 'px', g, m) for m in ('fpr', 'recall') for g in (REG, G, S)] for c in CATS]
    b = [[NAMES[g], t.cell(M7, 'split', g), t.cell(M7, 'split', g, 'recall')] for g in CONDS]
    bd = [[n, t.cell(cs, 'split', REG), t.cell(cs, 'split', S), f"**{t.d(cs, 'split', S, REG)}**", t.d(cs, 'split', G, REG), t.d(cs, 'split', S, G)] for n, cs in SETS.items()]
    sp = {}
    for n, cs in SETS.items():
        x = np.mean([o['splits'][c]['split', S, 'fpr'] - o['splits'][c]['split', REG, 'fpr'] for c in cs], axis=0) * 100
        sp[n] = f'{n} 평균 {x.mean():+.1f}%p, 2.5~97.5 백분위 [{np.percentile(x, 2.5):+.1f}, {np.percentile(x, 97.5):+.1f}], 양수인 분할 {int((x > 0).sum())}/{N_SPLIT}'
    n = o['info']
    return f'''## 3. 배포형 임계값

### 3.1 (a) SuperADD 자체의 train 기반 임계값 (테스트 데이터를 전혀 쓰지 않음)

임계값은 train 정상 이미지(모두 regular 조명)의 1/8에서 구한 픽셀 점수 95 백분위 × 1.421이다. 이 픽셀 임계값을 이미지 최댓값에 적용했다. MVTec AD 2 논문(4.2.2절)도 분할 임계값을 이미지 최댓값에 적용해 이미지를 분류한다. 이 임계값은 이미지 단위 recall을 목표로 만든 것이 아니다.

7개 범주 macro (%):

{table(['조건', 'FPR (최댓값)', 'recall (최댓값)', '참고: FPR (후처리 뒤)', '참고: recall (후처리 뒤)'], a)}

조명 간 차이 (%p):

{table(['범주', '판정 방법', '국소 − regular ΔFPR', '국소 − regular Δrecall', '전역 노출 − regular ΔFPR', '국소 − 전역 노출 ΔFPR'], ad, 2)}

범주별 (%, 최댓값 판정):

{table(['범주', 'threshold.txt', '(참고) R95 임계값', 'FPR regular', 'FPR 전역 노출', 'FPR 국소', 'recall regular', 'recall 전역 노출', 'recall 국소'], ac)}

- **regular에서 낮던 FPR({t.cell(M7, 'px', REG)}%)이 국소 조명에서 {t.cell(M7, 'px', S)}%로 뛴다.** 차이 {t.d(M7, 'px', S, REG)}%p는 R95 기준의 차이보다 크다. regular 정상 이미지로만 정한 임계값은 국소 조명으로 옮겨 가지 않는다.
- 저장된 맵은 float16이라 임계값에 거의 붙은 3장(rice 불량 1장, sheet_metal 국소 조명 정상 2장)은 원래 정밀도에서 판정이 바뀔 수 있다. 7개 범주 국소 조명 FPR에 주는 영향은 최대 약 1.2%p씩이다.
- 대신 regular의 recall은 {t.cell(M7, 'px', REG, 'recall')}%에 그친다. R95와 동작점이 다르므로 두 FPR을 직접 비교하면 안 된다.
- **vial은 이 임계값에서 모든 조명의 정상 이미지가 전부 오탐이다(FPR 100%).** R95 임계값에서는 regular 0%, 국소 10%로 가장 좋은 범주 중 하나인데, 배포형 임계값에서는 가장 나쁘다. vial을 뺀 macro만 보이면 이 실패가 가려지므로 논문에 함께 적어야 한다. 이미 모두 오탐이라 vial의 조명 간 차이는 0이고, 8개 범주 Δ가 그만큼 작아진다.

### 3.2 (b) scene 분리 보정

한 겹의 불량으로 정한 R95 임계값을 다른 겹에 적용하고 바꿔서 평균했다(분할 시드 [{SEED}, 31, 범주]). 임계값을 정한 scene과 평가한 scene이 겹치지 않는다. 보정에 다른 scene의 테스트 불량을 쓰므로 완전한 배포 조건은 아니다.

7개 범주 macro (%):

{table(['조건', 'FPR', 'recall'], b)}

{table(['범주', 'regular FPR (%)', '국소 조명 FPR (%)', '국소 − regular (%p)', '전역 노출 − regular (%p)', '국소 − 전역 노출 (%p)'], bd)}

- 분할 하나는 우연의 영향이 크므로 무작위 분할 {N_SPLIT}개로 확인했다. 국소 − regular ΔFPR: {sp['7개 범주']}. {sp['6개 범주']}. 이 범위는 CI가 아니라 분할에 따른 흔들림이다.
- **임계값을 다른 scene에서 정해도 국소 조명의 오탐 증가는 그대로다.** 한 겹의 정상이 범주당 2~6 scene뿐이라 개별 값은 거칠고, 재적합 부트스트랩의 특성상 점추정이 CI 끝에 놓이는 칸이 있다.
'''


def sec4(o):
    rows, note = [], {}
    mode_name = {'scene': '**새 방식**: scene 안에서 조명 라벨 섞기', 'image': '기존 방식: 이미지 단위로 섞기'}
    for m in ('scene', 'image'):
        for r in RULES:
            for e in ('pseudo', 'true'):
                ob = np.mean([o['perm'][c, m][0][r, e] for c in M7]) * 100
                nu = np.mean([o['perm'][c, m][1][r, e] for c in M7], axis=0) * 100
                p = (1 + (nu <= ob + 1e-7).sum()) / (1 + len(nu))
                note[m, r, e] = p
                rows.append([mode_name[m], r, '(i) 섞은 라벨의 국소' + (' **주**' if m == 'scene' else '') if e == 'pseudo' else '(ii) 진짜 국소 (보조)', f'{ob:+.1f}',
                             f'{nu.mean():+.1f} [{np.percentile(nu, 2.5):+.1f}, {np.percentile(nu, 97.5):+.1f}]', f'{ob - nu.mean():+.1f}', f'{p:.4f}' if p < 0.001 else f'{p:.3f}',
                             f'{min(1, 2 * p):.4f}' if p < 0.001 else f'{min(1, 2 * p):.3f}'])
    cal = o['calib']
    rate = {k: (v <= 0.05).mean() * 100 for k, v in cal.items()}
    adj = {r: (1 + (cal[r, 'true'] <= note['scene', r, 'true']).sum()) / (1 + len(cal[r, 'true'])) for r in RULES}
    return f'''## 4. 오라클 순열 명확화

- **기존 순열의 단위와 범위:** 단위는 **이미지**다. 범주마다 정상끼리, 불량끼리 조명 라벨을 모든 조명 조건에 걸쳐 섞는다(조건별 장수 유지). scene 구조는 무시한다. 점수는 그대로이므로 기준선 임계값(범주당 1개)은 바뀌지 않는다.
- **섞은 뒤 FPR을 평가하는 이미지:** 진짜 국소 조명 이미지가 **아니라**, 섞은 뒤 라벨이 shift인 정상 이미지다. 기준선 FPR과 오라클 FPR을 모두 이 이미지에서 재고 그 차이를 이득으로 쓴다. 따라서 귀무 이득은 조명과 무관한 가짜 그룹에 임계값을 맞출 때 생기는 과적합 이득이다.
- **DP 규칙(oracle_budget)의 목적함수:** 범주 안 **모든 조명 조건의 정상 오탐 합계를 최소화**한다. 국소 조명 오탐만 최소화하는 것이 아니다. 제약은 전체 불량에서 검출 수 ≥ ceil(0.95·n)이다. 합계가 같은 해가 여럿이면 검출 수가 적은 쪽 등 코드의 탐색 순서로 정해지므로, 국소 조명 몫은 최소가 아닐 수 있다. oracle_matched는 조건마다 기준선과 같은 수의 불량을 검출하는 가장 높은 임계값을 쓴다.

7개 범주 macro, 이득 = 국소 조명 ΔFPR@R95(음수가 좋음), 순열 {o['n_perm']}회:

{table(['순열', '규칙', '평가 이미지', '관측 이득 (%p)', '귀무 이득 평균 [95% 범위] (%p)', '초과 이득 (%p)', '단측 p (보정 전)', 'p (규칙 2개 Bonferroni)'], rows, 3)}

- **주 결과 (i): scene 구조를 지켜도 두 규칙의 초과 이득은 유의하지 않다**(p = {note['scene', RULES[0], 'pseudo']:.3f}, {note['scene', RULES[1], 'pseudo']:.3f}). 초과 이득의 점추정은 기존 방식보다 커졌다. scene 간 점수 차이를 통제하면 귀무 이득이 작아지기 때문이다.
- **보조 결과 (ii)는 다르게 나왔다.** 진짜 국소 조명 이미지에서 평가하면 p가 {note['scene', RULES[0], 'true']:.3f}, {note['scene', RULES[1], 'true']:.4f}이다. 그러나 이 p는 그대로 쓸 수 없다. 관측 이득은 임계값을 맞춘 그룹에서 재는데 귀무 이득은 맞춘 그룹과 다른 그룹에서 재므로, 조명 정보가 없어도 관측 쪽이 유리하다.
- **결과를 본 뒤 추가한 확인:** 섞은 라벨을 "진짜"로 두어 귀무가설이 참인 자료 2000개에 같은 검정을 적용했다. 명목 5%에서 (ii)는 {rate[RULES[0], 'true']:.1f}%, {rate[RULES[1], 'true']:.1f}%를 기각해 너무 관대했고, (i)는 {rate[RULES[0], 'pseudo']:.1f}%, {rate[RULES[1], 'pseudo']:.1f}%로 맞았다. 이 분포로 보정한 (ii)의 p는 {adj[RULES[0]]:.3f}, {adj[RULES[1]]:.3f}(규칙 2개 Bonferroni {min(1, 2 * adj[RULES[0]]):.3f}, {min(1, 2 * adj[RULES[1]]):.3f})이다.
- 종합하면 조명별 임계값이 우연 이상으로 도움이 된다는 확실한 근거는 없다. 다만 DP 규칙의 보정 p가 경계에 있으므로 **"조명 정보에 이득이 없다"고 단정하기보다 "이득을 확인하지 못했다"고 쓰는 것이 맞다.**
'''


def sec5(o):
    im = o['zones']['images']
    im = im[im.category != 'vial']
    n_vial = int(((o['zones']['images'].category == 'vial') & (o['zones']['images'].false_alarm == 1) & (o['zones']['images'].reg_fa == 0)).sum())
    sets = {'new': '새 오탐 (regular 정상 판정 → 국소 오탐)', 'both': '비교: regular와 국소 모두 오탐'}
    cnt, zone, dist, g_ = [], [], [], {}
    for k, name in sets.items():
        g = im[(im.false_alarm == 1) & (im.reg_fa == (k == 'both'))]
        z = g[g.has_region == 1]
        g_[k] = (g, z)
        cnt.append([name, len(g), g.groupby(['category', 'scene']).ngroups, len(z)] + [f'{(g.category == c).sum()} ({(z.category == c).sum()})' for c in M7])
        m = o['zones'][k]
        f = lambda q, s=100, sg=False: fmt([x * s for x in m.loc[q, ['value', 'lo', 'hi']]], sg)
        for q, zn in (('inside', '영역 안'), ('band', '경계 띠'), ('outside', '그 밖')):
            zone.append([name, zn, f'{round(z[q + "_16"].sum())}/{len(z)} ({z[q + "_16"].mean() * 100:.1f}%)', f'{z["area_" + q + "_16"].mean() * 100:.1f}%',
                         f(q + '_16'), f'{m.loc["area_" + q + "_16", "value"] * 100:.1f}', f('diff_' + q + '_16', 100, True)])
        dist.append([name, len(g), f'{g.dist_px.median():.0f}', f('dist_px', 1), f'{m.loc["random_dist_px", "value"]:.0f}', f'{g.near.mean() * 100:.1f}', f('near'), f'{m.loc["random_near", "value"] * 100:.1f}', f('reg_percentile', 1)])
    g, z = g_['new']
    n_ok = im[im.reg_fa == 0]
    return f'''## 5. 위치 분석: 새 오탐만

regular에서 정상 판정이던 7개 범주의 국소 조명 정상 이미지 {len(n_ok)}장 중 **{len(g)}장({g.groupby(['category', 'scene']).ngroups} scene)이 새 오탐**이다. 국소 조명 오탐 {int((im.false_alarm == 1).sum())}장 중 나머지 {len(g_['both'][0])}장은 regular에서도 이미 오탐이었다. 반대로 regular 오탐이 국소 조명에서 정상 판정이 된 이미지는 {int(((im.reg_fa == 1) & (im.false_alarm == 0)).sum())}장이다. vial의 새 오탐은 shift_1~3에서 {n_vial}장이며 아래 표에 넣지 않았다.

이미지 수 (괄호는 1.25배 영역이 있는 이미지):

{table(['이미지', '장수', 'scene 수', '영역 있음', *M7], cnt)}

최댓값의 위치, 영역이 있는 이미지만 (경계 띠 N = 16 맵 픽셀):

{table(['이미지', '구역', '합친 관측', '합친 무작위 기대', '범주 macro 관측 (%)', '범주 macro 기대 (%)', 'macro 관측 − 기대 (%p)'], zone, 2)}

regular 최댓값과의 거리 (맵 픽셀):

{table(['이미지', '장수', '합친 중앙값', '범주 macro 중앙값', '무작위 기대 (macro)', '16 px 이내, 합침 (%)', '16 px 이내, macro (%)', '무작위 기대 (%)', '새 위치의 regular 맵 백분위'], dist)}

- 새 오탐에서 영역 안 비율은 합쳐서 {z.inside_16.mean() * 100:.1f}%로 무작위 기대 {z.area_inside_16.mean() * 100:.1f}%보다 높아 보이지만, **{len(z)}장 중 {round(z.inside_16.sum())}장**이고 macro 차이의 CI는 0을 포함한다. 영역에 몰린다는 결론도, 몰리지 않는다는 결론도 낼 수 없다.
- **새 오탐의 최댓값은 거의 모두 다른 곳으로 옮겨 갔다.** regular 최댓값에서 16 px 이내인 것은 {round(g.near.sum())}/{len(g)}장뿐이다. regular에서도 오탐이던 이미지는 {round(g_['both'][0].near.sum())}/{len(g_['both'][0])}장이다.
- macro 값은 새 오탐이 1장뿐인 범주(fruit_jelly, sheet_metal)에도 같은 비중을 주고, 부트스트랩 반복에서 이미지가 하나도 뽑히지 않은 범주는 그 반복에서 빠진다. 합친 값과 함께 읽어야 한다.
'''


def sec6(t, o):
    lab = {'control_norm': '대조군 1: 이미지별 점수 정규화', 'c2': 'C-2: 조명 인지 임계값 맵', 'globalaug': '대조군 2: 전역 밝기 증강', 'spotlightaug': 'A v1: 스포트라이트 증강'}
    rows = []
    for m, name in lab.items():
        q = pd.read_csv(R / f'compare_{m}.csv')
        for n, sc in (('8개', 'macro_all'), ('7개', 'macro_excl_vial')):
            w = q[q.scope == sc].set_index('condition')
            f = lambda c, k, nd=1: fmt([w.loc[c, f'd_{k}{s}'] * 100 for s in ('', '_lo', '_hi')], True, nd)
            ok = w.loc[S, 'd_fpr_r95'] <= -0.10, w.loc[REG, 'd_segf1_badonly'] >= -0.01
            rows.append([name, n, f"{w.loc[S, 'fpr_r95_base'] * 100:.1f} → {w.loc[S, 'fpr_r95_method'] * 100:.1f}", f'**{f(S, "fpr_r95")}**', f(S, 'fpr_r90'), f(S, 'auroc'), f(REG, 'fpr_r95'),
                         f(REG, 'segf1_badonly', 2), ' / '.join('✔' if x else '✘' for x in ok) + (' → 계속' if all(ok) else ' → 전환')])
            assert not all(ok)
    a = o['aug']
    aug = []
    for mode, mn in (('spotlight', 'A v1'), ('global_matched', '대조군 2')):
        w = a[a['mode'] == mode]
        for kind, kn in (('none', '적용 안 함'), ('spotlight', '스포트라이트'), ('gradient', '그라디언트')):
            x = w[w.kind == kind]
            if kind == 'none':
                aug.append([mn, kn, f'{len(x)} ({len(x) / len(w) * 100:.1f}%)', '–', '–'])
                continue
            q = np.percentile(x.budget, [5, 50, 95])
            gain = (f'최대 이득 중앙값 {x.g_max.median():.2f} (최대 {x.g_max.max():.2f})' if mode == 'spotlight' and kind == 'spotlight' else
                    f'최소 {x.g_min.min():.2f}, 최대 {x.g_max.max():.2f} (한 이미지 안)' if mode == 'spotlight' else
                    f'균일 이득 {x.g_max.min():.2f}~{x.g_max.max():.2f}, 중앙값 {x.g_max.median():.2f}')
            aug.append([mn, kn, f'{len(x)} ({len(x) / len(w) * 100:.1f}%)', f'{q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}]', gain])
    u = a[(a['mode'] == 'global_matched') & (a.kind != 'none')]
    inr = u.g_max.between(0.8, 1.2).mean() * 100
    nb = a[a['mode'] == 'spotlight'].groupby('category').agg(bank=('n', 'size'), n=('n', 'first'))
    return f'''## 6. vial 포함·기타

### 6.1 판정 표, 8개 범주 (vial 포함)

기준선 대비 paired Δ. 국소 조명 그룹은 scene, regular는 이미지 단위 부트스트랩(기존 `compare_*.csv`의 8개 범주 행). 7개 범주 행은 `verdict_table.md`와 같은 값이다.

{table(['방법', '범주', '국소 FPR@R95 기준선 → 방법 (%)', '국소 ΔFPR@R95 (%p)', '국소 ΔFPR@R90', '국소 ΔAUROC', 'regular ΔFPR@R95', 'regular ΔSegF1 bad-only (pt)', 'FPR 목표 / 보호지표'], rows, 2)}

**vial을 넣어도 사전 등록 기준을 만족하는 방법은 없고, 네 판정은 모두 같다.** 다만 크기는 달라진다. 점수를 바꾸는 두 방법(대조군 1, C-2)은 vial에서 크게 나빠져 8개 범주에서 훨씬 나쁘고, C-2의 국소 조명 Δ는 CI 전체가 0보다 크다. 7개 범주 수치만 보이면 이 악화가 덜 드러난다.

### 6.2 vial을 따로 보고하기로 한 시점

| 시각 (KST) | 일 | 근거 |
|---|---|---|
| 2026-10-20 17:03 | vial 기준선 오탐을 계산한 첫 파일. SuperADD 자체 임계값의 이진 맵에서 vial 정상 이미지는 **모든 조명에서 전부 오탐** | 저장소 밖 `analysis_lighting/results/good_fp_by_lighting.csv`, `per_image.csv`의 파일 날짜 |
| 2026-12-08 18:08 | "vial은 별도 행으로 보고"가 작업 요청에 처음 나옴 | 로컬 작업 기록(저장소에 없음) |
| 2026-12-08 19:59 | 조명별 FPR@R95 표가 처음 나옴 (vial regular 0%, 국소 10%) | 로컬 작업 기록 |
| 2026-12-08 20:02 | 첫 커밋. 주 수치는 **8개 범주(vial 포함)**, vial은 별도 행도 둠 | 커밋 `c314d61` |
| 2026-12-08 20:18 | 주 수치를 **7개 범주(vial 제외)**로 변경 | 커밋 `2a15096` |
| 2026-12-08 21:00 | 방법 실행 전 사전 등록. 판정 기준을 7개 범주로 적음 | 커밋 `03c5db1` |

- **vial을 주 수치에서 빼기로 한 결정은 vial 기준선 오탐을 본 뒤에 문서로 정해졌다.** 10월 20일 분석보다 약 7주 뒤이고, FPR@R95 표가 나온 지 약 20분 뒤다. "결과를 보기 전에 정했다"고 쓸 수 없다.
- 별도 행으로 보고한다는 요청은 FPR@R95 표보다 먼저지만 10월 20일 분석보다는 늦다.
- 방법(C-2, A v1, 대조군)의 결과를 보기 전에 정한 것은 맞다. 단, 대조군 1의 결과는 20:54 커밋(`0d543d5`)에 있어 사전 등록 커밋보다 먼저 나왔고, vial 제외 커밋보다는 늦다.
- **제안서는 이 컴퓨터에서 찾지 못했다.** 제안서에 vial 제외가 적혀 있는지와 그 날짜는 직접 확인해야 한다. 저장소에는 제외한 이유도 적혀 있지 않다.
- 영향: 기준선의 국소 − regular ΔFPR@R95는 7개 범주 {t.d(M7, 'max', S, REG)}, 8개 범주 {t.d(CATS, 'max', S, REG)}로 결론이 같다. 영향이 큰 것은 3.1절의 배포형 임계값과 6.1절의 대조군 1, C-2다.

### 6.3 증강 세부

A v1과 대조군 2는 메모리 뱅크를 만드는 train 정상 이미지에만 적용한다. 이득장 G(x)를 곱하는 방식이다: I' = clip(I·G, 0, 1). 이미지 수는 늘리지 않고(원본을 증강본으로 대체), 추론과 임계값 산정용 이미지에는 적용하지 않는다.

| 항목 | 값 |
|---|---|
| 적용 확률 | 이미지마다 0.5. 적용하면 스포트라이트와 그라디언트를 1/2씩 |
| 스포트라이트 개수 | 1개 또는 2개 (같은 확률) |
| 세기 | 중심 이득 U(1.3, 2.5). 2개면 G = 1 + Σ(이득 − 1)·가우시안으로 더하므로 겹치면 최대 4.0 |
| 크기 | 가우시안 장축 σ = 이미지 짧은 변 × U(0.08, 0.30), 단축/장축 비 U(0.5, 1.0), 방향 U(0, π) |
| 위치 | 중심이 이미지 전체에서 균등. 물체 위치는 고려하지 않음 |
| 그라디언트 | 직선 방향 U(0, 2π), 가장 밝은 쪽/어두운 쪽 이득 비 U(1.3, 2.5), log 이득이 선형이고 평균 0 (한쪽은 밝고 한쪽은 어두움) |
| 대조군 2 | 같은 분포에서 G를 뽑고 mean\\|log G\\|가 같은 **균일** 이득으로 바꿈. 스포트라이트면 항상 밝게, 그라디언트면 밝게/어둡게 1/2 |
| 원본 0.8~1.2배 증강과의 관계 | 유지하고 겹쳐 적용. 순서는 조명 증강 → clip → U(0.8, 1.2) 곱하기 → clip. 기준선에도 이 밝기 증강은 있으므로, A v1과 대조군 2는 그 위에 더한 것 |
| 시드 | 조명 증강 `default_rng(0)`, 밝기 증강과 코어셋 `np.random.seed(42)`, 둘 다 범주마다 다시 시작 |

실제로 뽑힌 값 (8개 범주 합계, 증강 난수를 이미지 없이 다시 돌려 1/8 해상도에서 계산, 전체 해상도와의 예산 차이는 약 2% 이내):

{table(['방법', '종류', '이미지 수', '세기 예산 mean|log G|, 중앙값 [5, 95 백분위]'.replace('|', chr(92) + '|'), '이득'], aug, 2)}

- **A v1과 대조군 2의 세기는 이미지별로 짝지어진 것이 아니라 분포가 같은 것이다.** 시드는 같지만, 대조군 2가 그라디언트의 부호를 정하느라 난수를 하나 더 써서 첫 그라디언트 이후 두 난수열이 어긋난다. 사전 등록의 "같은 세기 예산"은 이 뜻으로 읽어야 한다.
- 대조군 2의 균일 이득은 {inr:.0f}%가 원본 증강 범위(0.8~1.2배) 안에 있어, 원본 증강과 겹치는 부분이 크다.

메모리 뱅크 (기준선, A v1, 대조군 2 공통):

| 항목 | 값 |
|---|---|
| 뱅크용 이미지 | train의 7/8 (번호를 8로 나눈 나머지가 0이 아닌 것). 나머지 1/8은 threshold.txt 산정용. 범주별 뱅크/전체: {', '.join(f'{c} {x.bank}/{x.n}' for c, x in nb.iterrows())} |
| 특징 | DINOv3 ViT-H+/16 (`dinov3_vith16plus`), 중간 층 7, 15, 23, 31, 각 1280차원, 정규화 없음 |
| 입력 | 가로세로 0.625배로 줄인 뒤 640 px 조각, 겹침 128 px |
| 코어셋 크기 | **층마다 100,000개**, 뱅크는 층마다 따로 (범주당 4 × 100,000 × 1280, float32 약 2 GB) |
| 추출 방식 | PatchCore의 greedy 코어셋이 아니라 밀도 기반 무작위 추출. 특징을 100개 부분집합으로 나눠, 가까운 이웃이 많은 점일수록 낮은 확률로 남기고, 모자라면 무작위로 채움 |
| 점수 | 층마다 최근접 이웃 거리 / 1280, 맵 크기로 보간한 뒤 네 층 평균 |

### 6.4 보호지표 SegF1의 정의

보호지표는 **regular 조명, bad-only, 7개 범주 macro SegF1**이다(기준값 61.85, 방법의 하락 1pt 이내).

- **임계값:** 테스트에서 정하지 않는다. 각 모델의 `threshold.txt`(train 1/8 정상 이미지의 픽셀 점수 95 백분위 × 1.421)를 쓴다. 재학습한 방법은 자기 뱅크로 다시 구한 값을 쓴다. C-2는 기준선 임계값에 조명 편차로 만든 계수를 곱한 임계값 맵을 쓴다. 대조군 1은 이진 맵을 바꾸지 않으므로 Δ가 정의상 0이다. 이미지 판정용 R95 임계값과는 무관하다.
- **이진화:** 맵 > 임계값, 16방향 선분 닫힘 연산(반지름 26, 임계값의 0.8배를 넘는 픽셀만 추가), 구멍 채우기, 1픽셀 침식. 원본 후처리 그대로다.
- **들어가는 이미지:** regular 조명의 불량 이미지, 범주당 15장(105장). 정상 이미지는 넣지 않으므로 **정상 이미지의 오탐 픽셀은 이 지표에 나타나지 않는다.** 정상을 넣은 값은 따로 모니터링만 한다.
- **들어가는 픽셀:** 원본의 1/4 해상도 맵의 모든 픽셀. 정답 마스크도 같은 크기로 줄인다(선형 보간한 0/1 정수 마스크 > 0).
- **계산:** 범주 안 모든 이미지의 픽셀을 합쳐 F1 = 2TP/(2TP + FP + FN)을 하나 구하고, 범주별 값을 평균한다. 결함이 큰 이미지가 값을 좌우한다.

공식 평가와 다른 점:

| | 이 저장소의 보호지표 | 공식 (MVTec AD 2 논문, 평가 서버) | 챌린지 배포 유틸리티 `evaluate.py` |
|---|---|---|---|
| 데이터 | test_public, regular 불량만 | TEST_priv, TEST_priv,mix (정답 비공개) | test_public 불량, 모든 조명 |
| 임계값 | train 정상 기반 (SuperADD 규칙) | 참가자가 정함. 논문 기준선은 validation 정상 픽셀의 평균 + 3σ | 이미지마다 F1이 최대가 되는 값 (정답 사용) |
| 해상도 | 1/4 | 서버의 처리 방식은 확인하지 못함 | 원본 |
| 합치는 방식 | 범주 안 픽셀 풀링 | 논문은 픽셀 단위 F1이라고만 적음. 풀링 여부는 확인하지 못함 | 이미지별 F1의 평균 |

그래서 61.85는 공식 순위표의 SegF1과 직접 비교할 수 없다. 같은 이미지에서 기준선과 방법의 차이를 보는 용도로만 쓴다. 공식 정의는 [MVTec AD 2 논문](https://arxiv.org/abs/2503.21622) 4.2.2절을 보고 정리했고, VAND 4.0 서버의 채점 코드는 공개된 것을 찾지 못했다. 유틸리티 파일에도 공식 점수와 구현이 다를 수 있다고 적혀 있다.
'''


def main():
    o = rr.compute()
    t = Tab(o)
    figure(t)
    head = f'''# 리뷰 대응 분석

**이 문서의 모든 결과는 탐색 분석(리뷰 대응)이다.** 외부 리뷰를 받은 뒤 추가했고 사전 등록(2026-12-08)에 없으며, 판정에 쓰지 않는다. 재학습과 재추론 없이 저장된 맵과 점수만 썼다. 정의는 계산 전에 [README](../README.md)에 고정했다(커밋 `dd1b883`). 계산 뒤에 추가한 것은 4절의 순열 보정 확인 하나이며 그 자리에 표시했다.

괄호는 95% 부트스트랩 CI(scene 재표집, 매 반복 임계값 재적합, B={B}, 시드 {SEED}). 7개 범주 = vial 제외, 6개 범주 = {', '.join(M6)}. CI는 다중 비교를 보정하지 않았다.

## 요약

1. 공통 R95 임계값에서 실제 recall은 regular {t.cell(M7, 'max', REG, 'recall').split(' ')[0]}%, 국소 조명 {t.cell(M7, 'max', S, 'recall').split(' ')[0]}%로 다르다. 기존 CI는 이미 임계값을 재적합한 것이었고, 국소 − regular ΔFPR@R95는 {t.d(M7, 'max', S, REG)}%p, 국소 − 전역 노출은 {t.d(M7, 'max', S, G)}%p다. recall 0.80~0.99 모든 지점에서 국소 조명의 FPR이 높다.
2. 최댓값 대신 상위 0.1%, 1% 픽셀 평균을 써도 오탐 증가는 남는다({t.d(M7, 'top0.1pct', S, REG)}, {t.d(M7, 'top1pct', S, REG)}%p). 상위 0.1%에서는 AUROC도 떨어진다({t.d(M7, 'top0.1pct', S, REG, 'auroc')}%p).
3. 테스트 데이터를 쓰지 않는 SuperADD 자체 임계값에서는 FPR이 regular {t.cell(M7, 'px', REG).split(' ')[0]}% → 국소 {t.cell(M7, 'px', S).split(' ')[0]}%로 는다. vial은 모든 조명에서 FPR 100%다. scene 분리 보정에서도 {t.d(M7, 'split', S, REG)}%p 는다.
4. scene 구조를 지킨 순열에서도 두 오라클 규칙의 초과 이득은 유의하지 않다. 보조 평가는 경계에 있어 "이득이 없다"고 단정할 수는 없다.
5. 새 오탐 31장의 최댓값은 거의 모두 regular와 다른 곳에 있다. 스포트라이트 영역에 몰리는지는 표본(영역 있는 15장)이 적어 결론을 낼 수 없다.
6. vial을 넣어도 네 방법의 판정은 같다. 다만 vial 제외는 vial 기준선 오탐을 본 뒤에 정해졌다.
'''
    foot = '''## 재현

```bash
python -m eval.topk_scores              # 저장된 맵 필요 → results/topk_image_scores.csv (커밋되어 있음)
python scripts/make_review_response.py  # results/의 csv만 필요 (numpy, pandas, scipy, matplotlib, opencv, torch), 1분 이내 → 이 문서와 그림
```
'''
    g = o['zones']['images']
    q = g[(g.category != 'vial') & (g.false_alarm == 1) & (g.reg_fa == 0)]
    assert (len(q), int(q.has_region.sum())) == (31, 15)
    (R / 'review_response.md').write_text('\n'.join([head, sec1(t, o), sec2(t), sec3(t, o), sec4(o), sec5(o), sec6(t, o), foot]))
    print('wrote results/review_response.md and review_response_recall_curve.png')


if __name__ == '__main__':
    main()
