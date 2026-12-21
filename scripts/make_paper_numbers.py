"""Collect every number for the paper in results/paper_numbers.md from the tables in results/ (nothing is recomputed;
only the Bonferroni column, 8 x p, is derived here). Existing markdown tables are copied verbatim so that rounding
is the same everywhere.

Usage: python scripts/make_paper_numbers.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
PRE, EXP, BASE = '**[사전 등록]**', '**[탐색 분석]**', '**[기준선 측정]**'
METHODS = {'control_norm': '대조군 1: 이미지별 점수 정규화', 'c2': 'C-2: 조명 인지 임계값 맵',
           'globalaug': '대조군 2: 전역 밝기 증강', 'spotlightaug': 'A v1: 스포트라이트 증강'}


def sec(name, heading, after=None, level='####'):
    """Body of the section `heading` in results/<name>.md (after the heading `after`), deeper headings demoted."""
    t = (R / f'{name}.md').read_text()
    if after:
        t = t[t.index('\n' + after) + 1:]
    m = re.search(r'^(#+) ' + re.escape(heading) + r'.*$', t, re.M)
    assert m, (name, heading)
    body = t[m.end():]
    end = re.search(r'^#{1,%d} ' % len(m.group(1)), body, re.M)
    body = body[:end.start()] if end else body
    return re.sub(r'^#+ ', level + ' ', body, flags=re.M).strip()


def rows(text):
    return [[x.strip().replace('**', '') for x in l.strip('|').split('|')] for l in text.splitlines() if l.startswith('| ')]


COND = {'spotlight': '국소 조명 그룹 (shift_*)', 'regular': 'regular'}
SCOPE = {'macro_excl_vial': '주 수치: 7개 범주 macro (vial 제외)', 'vial': 'vial (별도 행)'}


def compare_row(name, scope, cond):
    """Cells of results/compare_<name>.md: condition, n_cat, n, base -> method, dR95, dR90, dAUROC, dSegF1 x2, unit."""
    r = [c for c in rows(sec(f'compare_{name}', SCOPE[scope])) if c[0].replace('†', '').strip() == COND[cond]]
    assert len(r) == 1 and len(r[0]) == 10, (name, scope, cond, r)
    return r[0]


def method_table(cond, scope='macro_excl_vial'):
    out = ['| 방법 | n 정상/불량 | FPR@R95 기준선 → 방법 (%) | ΔFPR@R95 (%p) | ΔFPR@R90 (%p) | ΔAUROC (%p) | ΔSegF1 bad-only (pt) | ΔSegF1 정상 포함 (pt) | CI 단위 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    out += [f'| {label} | ' + ' | '.join(compare_row(k, scope, cond)[2:]) + ' |' for k, label in METHODS.items()]
    return '\n'.join(out)


def control_table():
    out = ['| 비교 | n 정상/불량 | 국소 조명 ΔFPR@R95 (%p) | 국소 조명 ΔFPR@R90 (%p) | 국소 조명 ΔAUROC (%p) |', '|---|---:|---:|---:|---:|']
    for k, label in [('c2_vs_control_norm', 'C-2 − 대조군 1'), ('spotlightaug_vs_globalaug', 'A v1 − 대조군 2')]:
        c = compare_row(k, 'macro_excl_vial', 'spotlight')
        out.append(f'| {label} | {c[2]} | {c[4]} | {c[5]} | {c[6]} |')
    return '\n'.join(out)


def bonferroni():
    t = pd.read_csv(R / 'oracle_null.csv')
    k = len(t)
    out = ['| # | 규칙 | 그룹 | 관측 Δ (%p) | 단측 p (보정 전) | Bonferroni p (×8, 최대 1) | 0.05에서 유의 |', '|---:|---|---|---:|---:|---:|---|']
    shown = {(c[0], c[1]): c[2] for c in rows(sec_table('oracle_null'))}
    for i, r in enumerate(t.itertuples(), 1):
        p = min(1, r.p_one_sided * k)
        out.append(f"| {i} | {r.rule} | {r.group} | {shown[r.rule, r.group]} | {r.p_one_sided:.3f} | {p:.3f} | {'예' if p < 0.05 else '아니오'} |")
    assert k == 8
    return '\n'.join(out)


def sota():
    t = pd.read_csv(R / 'sota_reproduction.csv')
    kind = {'best F1 on test_public (oracle)': 'test에서 고른 최적 F1 임계값', 'method binarisation, no test labels': '방법 자체의 이진화',
            'fixed, from train split': 'train에서 정한 고정 임계값'}
    img = {'bad only': '불량만 (논문 설정)', 'good+bad': '정상+불량'}
    out = ['| 방법 | 평가 이미지 | 픽셀 AUROC₀.₀₅ (%) | SegF1 (%) | SegF1 임계값 |', '|---|---|---:|---:|---|']
    for (m, s), g in t.groupby(['method', 'image_set'], sort=False):
        r = g[g.category == 'mean'].iloc[0]
        out.append(f'| {m} | {img[s]} | {r.pixel_auroc005 * 100:.2f} | {r.segf1 * 100:.2f} | {kind[r.segf1_threshold]} |')
    cats = [c for c in t.category.unique() if c != 'mean']
    cols = list(t.groupby(['method', 'image_set'], sort=False).groups)
    out += ['', '범주별 (AUROC₀.₀₅ / SegF1, %):', '', '| 범주 | ' + ' | '.join(f'{m} ({img[s].split(" (")[0]})' for m, s in cols) + ' |', '|---|' + '---:|' * len(cols)]
    for c in cats:
        cells = []
        for m, s in cols:
            r = t[(t.method == m) & (t.image_set == s) & (t.category == c)].iloc[0]
            cells.append(f'{r.pixel_auroc005 * 100:.2f} / {r.segf1 * 100:.2f}')
        out.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def efficiency():
    t = pd.read_csv(R / 'efficiency.csv')
    e = t.iloc[0]
    rows = [('입력 해상도 (가로×세로)', lambda r: f'{r.image_w}×{r.image_h}'), ('측정 이미지 수 (워밍업 제외)', lambda r: f'{r.n_timed} (+워밍업 {r.n_warmup})'),
            ('지연 p50 (초/장)', lambda r: f'{r.latency_p50_s:.2f}'), ('지연 p95 (초/장)', lambda r: f'{r.latency_p95_s:.2f}'),
            ('지연 평균 (최소–최대)', lambda r: f'{r.latency_mean_s:.2f} ({r.latency_min_s:.2f}–{r.latency_max_s:.2f})'),
            ('최대 GPU 메모리, 할당 (GiB)', lambda r: f'{r.gpu_mem_peak_allocated_gib:.2f}'),
            ('최대 GPU 메모리, 예약 (GiB)', lambda r: f'{r.gpu_mem_peak_reserved_gib:.2f}'),
            ('로딩 직후 GPU 메모리, 할당 (GiB)', lambda r: f'{r.gpu_mem_after_load_gib:.2f}'),
            ('모델 로딩, 디스크 캐시 비움 (초)', lambda r: f'{r.load_cold_s:.1f}'), ('모델 로딩, 디스크 캐시 있음 (초)', lambda r: f'{r.load_warm_s:.1f}'),
            ('메모리 뱅크 (범주당)', lambda r: f'{r.bank_file_bytes / 1e9:.2f} GB ({r.bank_layers}층 × {r.bank_vectors_per_layer:,}개 × {r.bank_dim}차원, float32)'),
            ('(참고) PNG 읽기 p50 (초/장)', lambda r: f'{r.read_png_p50_s:.3f}')]
    out = ['| 항목 | ' + ' | '.join(t.category) + ' |', '|---|' + '---:|' * len(t)]
    out += [f'| {name} | ' + ' | '.join(g(r) for r in t.itertuples()) + ' |' for name, g in rows]
    out += ['', f'- **조건:** {e.gpu} 1장(GPU 1, 전력 제한 300 W), 배치 {e.batch}, 원본 해상도 입력(모델 안에서 ×{e.resize_factor} 축소, 640 px 타일), PyTorch {e.torch}, CUDA {e.cuda}, Python {e.python}.',
            '- 지연 = 메모리에 올라온 이미지 텐서에서 anomaly map과 이진 맵(NumPy)이 나올 때까지. CPU 후처리를 포함하고 PNG 읽기는 뺀다.',
            '- rice의 해상도(2448×2048)는 fabric, wallplugs, walnuts와 같다. can은 더 작은 해상도의 예다.',
            '- 로딩 = DINOv3 가중치와 메모리 뱅크를 GPU에 올릴 때까지. torch.hub가 저장소를 확인하는 시간도 들어간다.',
            f'- 확인: 측정한 이미지의 맵 최댓값과 기존 점수표의 차이는 최대 {t.max_score_diff.max():.1g}이다. 이 추론은 시간 측정용이며, 보고한 정확도 수치는 바꾸지 않았다.']
    return '\n'.join(out)


def counts():
    t = pd.read_csv(R / 'superadd_image_scores.csv')
    order = ['regular', 'overexposed', 'underexposed', 'shift_1', 'shift_2', 'shift_3', 'shift_4']
    p = t.groupby(['category', 'lighting', 'label']).size().unstack(fill_value=0)
    out = ['| 범주 | scene 정상/불량 | ' + ' | '.join(order) + ' | 합계 |', '|---|---:|' + '---:|' * 8]
    for c, g in t.groupby('category'):
        sc = [g[g.label == x].scene.nunique() for x in ('good', 'bad')]
        cells = [f"{p.loc[(c, k), 'good']}/{p.loc[(c, k), 'bad']}" if (c, k) in p.index else '–' for k in order]
        out.append(f"| {c} | {sc[0]}/{sc[1]} | " + ' | '.join(cells) + f" | {(g.label == 'good').sum()}/{(g.label == 'bad').sum()} |")
    same6 = ['can', 'fabric', 'rice', 'sheet_metal', 'wallplugs', 'walnuts']
    for name, cats in [('**8개 범주**', sorted(t.category.unique())), ('**7개 범주 (vial 제외)**', [c for c in t.category.unique() if c != 'vial']),
                       ('**6개 범주**', same6), ('**5개 범주**', [c for c in same6 if c != 'sheet_metal'])]:
        g = t[t.category.isin(cats)]
        cells = [f"{((g.lighting == k) & (g.label == 'good')).sum()}/{((g.lighting == k) & (g.label == 'bad')).sum()}" for k in order]
        sc = [g[g.label == x].groupby('category').scene.nunique().sum() for x in ('good', 'bad')]
        out.append(f"| {name} | {sc[0]}/{sc[1]} | " + ' | '.join(cells) + f" | {(g.label == 'good').sum()}/{(g.label == 'bad').sum()} |")
    return '\n'.join(out)


def figure1():
    t = (R / 'figure1.md').read_text()
    t = t[t.index('## 해석'):t.index('## 참고')]
    return re.sub(r'^#+ ', '#### ', t, flags=re.M).strip()


def main():
    vial = 'vial (별도 행)'
    seven = '주 수치: 7개 범주 macro (vial 제외)'
    d = '조명 간 비교 (Δ, scene 부트스트랩)'
    md = f'''# 논문 수치 묶음 (MVTec AD 2 test_public)

`python scripts/make_paper_numbers.py`가 `results/`의 표에서 모은 파일이다. 직접 고치지 말 것. 각 절에 원본 파일을 적었다.

## 읽는 법

- {PRE} 2026-12-08에 실행 전에 고정한 비교와 판정 기준. {EXP} 사전 등록에 없거나 결과를 본 뒤 추가한 분석으로, 판정에 쓰지 않는다. {BASE} 방법 비교 이전에 잰 기준선 값. 지표(FPR@R95)와 7개 범주 범위는 사전 등록 전에 정했고, 가설 검정이 아니다.
- 괄호는 95% 퍼센타일 부트스트랩 CI, 시드 20261208, B=2000(픽셀 AUROC만 B=1000). 단일 조명은 이미지 단위, 조명 그룹과 조명 간 Δ는 scene 단위 재표집.
- FPR@R95/R90: 범주마다 불량 이미지 전체(모든 조명)에서 recall 0.95/0.90이 되는 임계값 하나를 정해 정상 이미지에 적용한 오탐지율. 이미지 점수 = anomaly map 최댓값.
- 전체 수치는 범주별 값의 macro 평균. 7개 범주 = vial 제외(주 수치), 6개 범주 = 조명 조건이 모두 있는 범주, 5개 범주 = 6개에서 sheet_metal 제외.
- ΔFPR은 음수가 좋다. n은 정상/불량 이미지 수.
- 국소 조명 = shift_1~3(vial은 shift_4까지, fruit_jelly는 shift_1만). † sheet_metal의 shift는 두 번째 링 조명.

## 1. 데이터 수 (정상/불량 이미지)

{counts()}

Figure 1의 n: 국소 조명 정상 182장(7개 범주 167장 + vial 15장, shift_4 제외).

## 2. 기준선 (SuperADD)

### 2.1 7개 범주 {BASE} (`baseline_table.md`)

{sec('baseline_table', seven)}

조명 간 차이:

{sec('baseline_table', seven, after='## ' + d)}

주의: 7개 범주에서는 fruit_jelly에 shift_1만 있어 조건마다 평균하는 범주가 다르다. 같은 범주끼리의 비교는 2.2와 2.3이다.

### 2.2 6개 범주 {EXP} (`same_category.md`)

{sec('same_category', '6개 범주: 조건별')}

{sec('same_category', '6개 범주: 조명 간 차이 (%p)')}

### 2.3 5개 범주 (sheet_metal 제외) {EXP} (`same_category.md`)

{sec('same_category', '5개 범주 (sheet_metal 제외): 조건별')}

{sec('same_category', '5개 범주: 조명 간 차이 (%p)')}

### 2.4 범주별 국소 조명 − regular {EXP} (`same_category.md`)

{sec('same_category', '범주별: 국소 조명 − regular (차이가 큰 순서)')}

### 2.5 픽셀 SegF1, 7개 범주 {BASE} (`segf1_table.md`)

{sec('segf1_table', seven)}

{sec('segf1_table', seven, after='## ' + d)}

### 2.6 부록: 8개 범주 macro {BASE} (`baseline_table.md`)

{sec('baseline_table', '부록 A. 8개 범주 macro (vial 포함)')}

## 3. 방법 비교와 판정 {PRE} (`verdict_table.md`, `compare_*.csv`)

기준: 국소 조명 ΔFPR@R95 ≤ −10%p 그리고 regular ΔSegF1(bad-only) ≥ −1pt. **네 방법 모두 기준을 만족하지 못했다.** 사전 등록한 A+C(A v1 + C-2)는 결과 표가 없다(이 저장소에 실행 결과 없음). 논문에 적을 때 미실행으로 밝혀야 한다.

- **대조군 1은 예외다.** 규칙과 판정 기준은 같은 사전 등록 절에 있지만, 결과는 사전 등록 커밋(`03c5db1`, 2026-12-08 21:00) 직전에 이미 계산돼 커밋됐다(`0d543d5`, 20:54). 엄밀히 "실행 전 고정"은 C-2, 대조군 2, A v1에만 해당한다.
- 대조군 1의 국소 조명 ΔFPR@R95 CI 하한은 −11.6이 맞다. `verdict_table.md`의 −11.7은 소수 넷째 자리로 반올림한 csv를 다시 반올림해서 생긴 차이다.

### 3.1 국소 조명 그룹 (7개 범주)

{method_table('spotlight')}

### 3.2 regular 조명 (7개 범주, 보호지표 = ΔSegF1 bad-only)

{method_table('regular')}

### 3.3 짝 대조군 대비

{control_table()}

### 3.4 같은 범주로 다시 계산한 국소 조명 Δ {EXP} (`same_category.md`)

판정은 사전 등록한 7개 범주로만 한다.

6개 범주:

{sec('same_category', '6개 범주', after='## 방법별 국소 조명')}

5개 범주:

{sec('same_category', '5개 범주', after='## 방법별 국소 조명')}

## 4. 재학습 방법의 범주별 결과 (`retrain_by_category.md`)

사전 등록한 방법의 범주별 분해다. 판정은 7개 범주 macro로만 하므로 {EXP}로 취급한다. CI는 paired scene 부트스트랩. n은 1절 표의 범주별 장수와 같다.

### 4.1 A v1

{sec('retrain_by_category', 'A v1 (스포트라이트 증강)')}

### 4.2 대조군 2

{sec('retrain_by_category', '대조군 2 (전역 밝기 증강)')}

## 5. 오라클 임계값 {EXP} (`oracle_threshold.md`, `oracle_null.md`)

### 5.1 7개 범주

{sec('oracle_threshold', seven)}

### 5.2 순열 귀무분포 (7개 범주, 순열 1000회)

{sec_table('oracle_null')}

### 5.3 Bonferroni 보정 대상 8개 검정

{bonferroni()}

보정 후 유의한 검정은 없다. 보정 전 p=0.043도 조명 정보의 이득을 보이는 근거로 쓰지 않는다.

### 5.4 8개 범주

{sec('oracle_threshold', '부록: 8개 범주 macro')}

### 5.5 범주별

{sec('oracle_threshold', '부록: 범주별')}

## 6. 픽셀 AUROC₀.₀₅ {EXP} (`pixel_auroc_by_lighting.md`)

### 6.1 7개 범주

{sec('pixel_auroc_by_lighting', seven)}

### 6.2 8개 범주

{sec('pixel_auroc_by_lighting', '부록: 8개 범주 macro')}

## 7. vial (macro에서 제외한 범주)

### 7.1 이미지 지표 {BASE}

{sec('baseline_table', vial)}

{sec('baseline_table', 'vial', after='## ' + d)}

### 7.2 SegF1 {BASE}

{sec('segf1_table', vial)}

### 7.3 픽셀 AUROC₀.₀₅ {EXP}

{sec('pixel_auroc_by_lighting', 'vial')}

### 7.4 네 방법, 국소 조명 (shift_1~4) {PRE} 비교, 판정 제외 범주

{method_table('spotlight', 'vial')}

### 7.5 네 방법, regular

{method_table('regular', 'vial')}

## 8. Figure 1 {EXP} (`figure1.md`, `figure1.pdf`)

{figure1()}

## 9. 추론 효율 (SuperADD 기준선) {EXP} (`efficiency.csv`)

{efficiency()}

## 10. 재현한 SOTA 수치, 8개 범주 평균 {BASE} (`sota_reproduction.csv`)

**세 방법의 원래 수치는 평가 조건이 달라 그대로 순위를 매기면 안 된다.** SuperADD 83.93/62.61은 불량 이미지만 쓴 논문 설정이고, SuperAD와 RoBiS는 정상 이미지까지 넣은 값이다. 같은 이미지로 비교하려면 SuperADD는 84.53/60.71을 쓴다. SuperAD의 SegF1은 test에서 F1이 최대인 임계값을 쓴 상한이라, 고정 임계값을 쓴 다른 두 값보다 유리하다. 평가 해상도도 방법마다 다를 수 있다.

{sota()}
'''
    (R / 'paper_numbers.md').write_text(re.sub(r'\n{3,}', '\n\n', md))
    print(f'wrote results/paper_numbers.md ({len(md.splitlines())} lines)')


def sec_table(name):
    return '\n'.join(x for x in (R / f'{name}.md').read_text().splitlines() if x.startswith('|'))


if __name__ == '__main__':
    main()
