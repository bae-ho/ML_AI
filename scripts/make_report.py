"""Build results/presentation.pdf (slides) and results/summary_1page.pdf from the tables in results/.

Displayed values come from the results/*.md tables (the CSVs hold 4 decimals, so rounding them again can differ by
0.1); plot positions come from the CSVs. Images come from demo/figures (scripts/demo.py). Needs Google Chrome.
Usage: python scripts/make_report.py [--version v1.2]
"""
import argparse
import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
BLUE, RED, INK, MUTE, GRID = '#0072B2', '#D55E00', '#1a1a1a', '#5c5c5c', '#dddddd'
URL = 'https://github.com/bae-ho/ML_AI'


def sg(v, nd=1):
    v = round(v * 100, nd)
    return f'{v + 0:+.{nd}f}'.replace('-', '−')


def lv(r, m):
    return fmt(base(r.name, m))


def cells(file, first, section=None):
    """Cells of the first table row in results/<file>.md whose first cell is `first` (after heading `section`)."""
    t = (R / f'{file}.md').read_text()
    if section:
        t = t[t.index(section):]
    for line in t.splitlines():
        c = [x.strip().replace('**', '') for x in line.strip('|').split('|')]
        if line.startswith('|') and c[0] == first:
            return c
    raise KeyError((file, first))


def fmt(c):
    """'x [a, b]' -> bold estimate, small CI."""
    v, _, rest = c.replace('-', '−').partition(' [')
    return f'<b>{v}</b>' + (f' <small>[{rest}</small>' if rest else '')


BASE = {'regular': 'regular', 'overexposed': 'overexposed', 'underexposed': 'underexposed', 'shift_1': 'shift_1 †', 'shift_2': 'shift_2 †',
        'shift_3': 'shift_3 †', 'global_exposure': '전역 노출 그룹 (over+under)', 'spotlight': '국소 조명 그룹 (shift_*) †',
        'all_lighting': '전체 조명 †', 'spotlight - regular': 'spotlight - regular'}


def base(cond, m):
    c = cells('baseline_table', BASE[cond])
    return c[{'fpr_r95': 3, 'auroc': 5}[m]]


def verdict(label, col):  # 3 ΔFPR@R95, 5 ΔAUROC, 6 vs control, 8 regular ΔSegF1 bad-only
    return cells('verdict_table', label)[col]


def load():
    b = pd.read_csv(R / 'baseline_table.csv')
    b = b[b.scope == 'macro_excl_vial'].drop_duplicates('condition').set_index('condition')
    v = pd.read_csv(R / 'verdict_table.csv').set_index('method')
    full = {}
    for m in v.index:
        t = pd.read_csv(R / f'compare_{m}.csv')
        full[m] = t[t.scope == 'macro_excl_vial'].set_index('condition')
    o = pd.read_csv(R / 'oracle_null.csv').set_index(['rule', 'group'])
    p = pd.read_csv(R / 'pixel_auroc_by_lighting.csv')
    p = p[(p.scope == 'macro_excl_vial') & (p.setting != 'bad_only')].drop_duplicates('condition').set_index('condition')
    return b, v, full, o, p


def forest(rows, lo, hi, ticks, unit, ref=None, w=1140, rh=62, left=330, right=230, fs=21):
    """rows = [(label, value, lo, hi, colour, value text)]; point + 95% CI, one x axis."""
    x = lambda v: left + (v - lo) / (hi - lo) * (w - left - right)
    top, h = 34 if ref else 10, rh * len(rows)
    s = [f'<svg viewBox="0 0 {w} {top + h + 44}" width="{w}" font-size="{fs}" fill="{INK}">']
    for t in ticks:
        s.append(f'<line x1="{x(t)}" x2="{x(t)}" y1="{top}" y2="{top + h}" stroke="{"#999" if t == 0 else GRID}"/>'
                 f'<text x="{x(t)}" y="{top + h + 26}" text-anchor="middle" fill="{MUTE}" font-size="{fs - 3}">{str(t).replace("-", "−")}{unit}</text>')
    if ref:
        s.append(f'<line x1="{x(ref[0])}" x2="{x(ref[0])}" y1="{top}" y2="{top + h}" stroke="{MUTE}" stroke-width="1.5" stroke-dasharray="6 4"/>'
                 f'<text x="{x(ref[0])}" y="{top - 10}" text-anchor="middle" fill="{MUTE}" font-size="{fs - 2}">{ref[1]}</text>')
    for i, (lab, v, a, b, c, txt) in enumerate(rows):
        y = top + rh * (i + .5)
        s.append(f'<text x="0" y="{y + 7}">{lab}</text><line x1="{x(a)}" x2="{x(b)}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="3" stroke-linecap="round"/>'
                 f'<circle cx="{x(v)}" cy="{y}" r="8" fill="{c}" stroke="#fff" stroke-width="2"/>'
                 f'<text x="{w - right + 25}" y="{y + 7}">{txt}</text>')
    return ''.join(s) + '</svg>'


def fig(name):
    """Figure body without its own title and footer (both are restated on the slide)."""
    im = cv2.imread(str(ROOT / 'demo/figures' / name))
    h = im.shape[0]
    im = im[int(h * .105):int(h * .945)]
    return 'data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]).decode()


CREDIT = '이미지: MVTec AD 2 (MVTec Software GmbH, CC BY-NC-SA 4.0), 크기 조정·맵 추가'
SCOPE = 'MVTec AD 2 test_public, vial 제외 7개 범주 macro, 선과 괄호는 95% 부트스트랩 CI'


def slides(d, ver):
    b, v, full, o, p = d
    reg, sp, dl = b.loc['regular'], b.loc['spotlight'], b.loc['spotlight - regular']
    vs = v.loc['spotlightaug']
    vs_txt = verdict(vs.label, 6).replace('-', '−').replace(' [', '%p [')
    S = []
    add = lambda title, body, foot='': S.append(f'<section><h1>{title}</h1><div class="body">{body}</div><footer><span>{foot}</span><span>{len(S) + 1}</span></footer></section>')
    S.append(f'''<section class="cover"><div><p class="k">기계학습과 인공지능 텀프로젝트</p><h1>Under the Spotlight</h1>
<p class="sub">국소 조명에서 메모리 뱅크 이상탐지기(SuperADD)의 오탐 진단과 감소</p>
<p class="who">김배호<br>{URL} ({ver})</p></div></section>''')
    add('같은 정상 제품인데 조명이 바뀌면 불량으로 판정된다',
        f'<img src="{fig("wallplugs_001_regular_vs_shift_2.png")}">',
        f'wallplugs scene 001, 설명용으로 고른 사례. 청록 선은 임계값 이상 영역. {CREDIT}')
    add('목표와 판정 기준은 실행 전에 고정했다', f'''<div class="two"><div><h2>평가</h2><ul>
<li>기준 모델: SuperADD (DINOv3 ViT-H+, 메모리 뱅크)</li><li>이미지 점수: anomaly map의 최댓값</li>
<li>주 지표 FPR@R95: 범주별 불량 이미지의 95%를 검출하는 임계값에서 정상 이미지의 오탐률</li>
<li>임계값은 범주마다 하나이고 모든 조명에 똑같이 적용</li><li>국소 조명 = 추가 광원을 켠 조건 (shift_1~3)</li></ul></div>
<div><h2>사전 등록한 판정 기준 (12/8)</h2><ul><li>국소 조명 ΔFPR@R95 ≤ −10%p</li><li>regular 조명 ΔSegF1 ≥ −1pt</li>
<li>둘 다 만족하면 방법 개발을 계속하고, 아니면 분석 논문으로 전환</li><li>test_public은 보고에만 쓰고 튜닝에는 쓰지 않음</li></ul></div></div>''',
        'sheet_metal의 shift는 스포트라이트가 아니라 두 번째 링 조명이다. vial은 별도로 보고한다.')
    names = [('regular', 'regular (기본 조명)'), ('overexposed', 'overexposed (과노출)'), ('underexposed', 'underexposed (저노출)'),
             ('shift_1', '국소 조명 shift_1'), ('shift_2', '국소 조명 shift_2'), ('shift_3', '국소 조명 shift_3')]
    rows = [(n, *(b.loc[c, f'fpr_r95{k}'] * 100 for k in ('', '_lo', '_hi')), RED if 'shift' in c else BLUE,
             base(c, 'fpr_r95')) for c, n in names]
    add(f'국소 조명에서 오탐률이 {sg(dl.fpr_r95)[1:]}%p 높다',
        f'<p class="lead">정상 이미지 오탐률 FPR@R95 (%). 국소 조명 묶음 {sp.fpr_r95 * 100:.1f}%, regular {reg.fpr_r95 * 100:.1f}%, 차이 {sg(dl.fpr_r95)}%p [{sg(dl.fpr_r95_lo)}, {sg(dl.fpr_r95_hi)}]</p>'
        + forest(rows, 0, 100, [0, 20, 40, 60, 80, 100], '%', rh=56)
        + f'<p class="key"><i style="background:{BLUE}"></i>기본 조명과 노출 변화 <i style="background:{RED}"></i>국소 조명</p>', SCOPE)
    px = lambda c: f'<b>{p.loc[c, "pauroc"] * 100:.1f}</b> <small>[{p.loc[c, "lo"] * 100:.1f}, {p.loc[c, "hi"] * 100:.1f}]</small>'
    pd_ = p.loc['spotlight - regular']
    add('늘어난 것은 오탐이고, 픽셀 수준 성능은 거의 그대로다', f'''<table><tr><th>지표 (%)</th><th>regular</th><th>국소 조명</th><th>차이 (%p)</th></tr>
<tr><td>이미지 FPR@R95 (낮을수록 좋음)</td><td>{lv(reg, 'fpr_r95')}</td><td>{lv(sp, 'fpr_r95')}</td><td>{fmt(base('spotlight - regular', 'fpr_r95'))}</td></tr>
<tr><td>이미지 AUROC</td><td>{lv(reg, 'auroc')}</td><td>{lv(sp, 'auroc')}</td><td>{fmt(base('spotlight - regular', 'auroc'))}</td></tr>
<tr><td>픽셀 AUROC<sub>0.05</sub></td><td>{px('regular')}</td><td>{px('spotlight')}</td><td><b>{sg(pd_.pauroc)}</b> <small>[{sg(pd_.lo)}, {sg(pd_.hi)}]</small></td></tr></table>
<ul class="gap"><li>FPR@R95만 차이의 CI가 0을 벗어난다.</li><li>픽셀 지표만 보면 국소 조명의 오탐 증가를 놓친다.</li></ul>''', SCOPE)
    add('네 가지 방법을 시험했다', '''<table class="l"><tr><th>방법</th><th>바꾼 것</th><th>확인하려는 것</th></tr>
<tr><td><b>대조군 1</b> 점수 정규화</td><td>이미지 점수를 그 맵의 중앙값과 MAD로 정규화</td><td>단순 정규화로 충분한가</td></tr>
<tr><td><b>C-2</b> 조명 인지 임계값</td><td>추정한 조명이 정상 범위를 벗어난 곳의 임계값을 높임</td><td>조명을 알면 판정 기준을 고칠 수 있는가</td></tr>
<tr><td><b>대조군 2</b> 전역 밝기 증강</td><td>A v1과 같은 세기의 균일한 밝기 변화로 재학습</td><td>밝기 다양성만으로 충분한가</td></tr>
<tr><td><b>A v1</b> 스포트라이트 증강</td><td>합성 스포트라이트와 그라디언트로 재학습</td><td>국소 조명의 공간 구조가 도움이 되는가</td></tr></table>''',
        '합성 조명 범위와 β 선택 규칙은 실행 전에 고정했고, 튜닝에는 train과 validation만 썼다.')
    lab = {'control_norm': '대조군 1: 점수 정규화', 'c2': 'C-2: 조명 인지 임계값', 'globalaug': '대조군 2: 전역 밝기 증강', 'spotlightaug': 'A v1: 스포트라이트 증강'}
    rows = [(lab[m], r.d_spotlight_fpr_r95 * 100, r.d_spotlight_fpr_r95_lo * 100, r.d_spotlight_fpr_r95_hi * 100, BLUE,
             verdict(r.label, 3).replace('-', '−')) for m, r in v.iterrows()]
    assert not v.fpr_goal_met.any()
    add('네 방법 모두 목표 −10%p에 미치지 못했다',
        f'<p class="lead">기준선 대비 국소 조명 ΔFPR@R95 (%p), 왼쪽일수록 좋음. 기준선 {sp.fpr_r95 * 100:.1f}%</p>'
        + forest(rows, -15, 15, [-15, -10, -5, 0, 5, 10, 15], '', ref=(-10, '목표 −10%p'), rh=66)
        + f'<ul class="gap"><li>두 증강은 5%p 정도 낮췄지만 CI가 0을 포함한다.</li><li>보호지표(regular ΔSegF1 ≥ −1pt)는 C-2만 어겼다: {sg(v.loc["c2"].d_regular_segf1_badonly, 2)}pt.</li></ul>', SCOPE)
    cats = ['fabric', 'walnuts', 'rice', 'can', 'fruit_jelly', 'sheet_metal', 'wallplugs']
    cell = lambda m, c: fmt(cells('retrain_by_category', c, {'spotlightaug': '## A v1', 'globalaug': '## 대조군 2'}[m])[2])
    add('스포트라이트 증강이 단순 밝기 증강보다 낫다는 근거는 없다', f'''<p class="lead">A v1 − 대조군 2의 국소 조명 FPR@R95 차이: <b>{vs_txt}</b></p>
<table class="t"><tr><th>범주별 국소 조명 ΔFPR@R95 (%p)</th><th>A v1</th><th>대조군 2</th></tr>'''
        + ''.join(f'<tr><td>{c}</td><td>{cell("spotlightaug", c)}</td><td>{cell("globalaug", c)}</td></tr>' for c in cats) + '</table>',
        '범주별 값은 기준선 대비 변화이며 방향만 참고한다. 괄호는 95% scene 부트스트랩 CI. vial 제외.')
    ok_ = lambda r: cells('oracle_null', r)  # first match = spotlight row
    orow = lambda r, n: f'<tr><td>{n}</td><td>{fmt(ok_(r)[2])}</td><td>{fmt(ok_(r)[3])}</td><td>{ok_(r)[5]}</td></tr>'
    add('조명별로 임계값을 최적화해도 조명 정보의 이득은 확인되지 않았다', f'''<p class="lead">테스트 라벨로 조명별 임계값을 정한 상한(오라클)과, 조명 라벨을 섞은 순열 1000회의 비교</p>
<table><tr><th>규칙</th><th>실제 조명 라벨<br>ΔFPR@R95 (%p)</th><th>섞은 라벨 평균<br>[95% 범위] (%p)</th><th>단측 p<br>(보정 전)</th></tr>
{orow('oracle_matched', '조건별 recall을 기준선과 같게')}{orow('oracle_budget', '전체 recall 0.95에서 오탐 최소')}{orow('oracle_cond', '참고: 조건 안에서 recall 0.95')}</table>
<ul class="gap"><li>주 규칙 두 개의 이득은 라벨을 섞어도 거의 같다. 이득의 대부분은 테스트 데이터에 맞춘 효과다.</li>
<li>참고 규칙의 p={o.loc[('oracle_cond', 'spotlight'), 'p_one_sided']:.3f}은 다중 비교 보정 전이다. 8개 검정에 Bonferroni 보정을 하면 {o.loc[('oracle_cond', 'spotlight'), 'p_one_sided'] * 8:.2f}이다.</li></ul>''',
        '오라클은 상한을 재기 위한 분석이며 어떤 방법의 설정에도 쓰지 않았다. vial 제외 7개 범주 macro.')
    add('시연: 임계값은 그대로 두고 조명만 바꾼다', f'<img src="{fig("walnuts_001_regular_vs_shift_1.png")}">',
        f'walnuts scene 001, 설명용으로 고른 사례. 실행: <code>scripts/demo.py --live</code>, 백업: demo/backup_video.mp4. 이미지: MVTec AD 2 (CC BY-NC-SA 4.0), 크기 조정·맵 추가')
    add('결론: 방법 개발에서 실패 원인 분석으로 전환한다', f'''<div class="two"><div><h2>결론</h2><ul>
<li>국소 조명은 오탐률을 {sg(dl.fpr_r95)[1:]}%p 높인다.</li><li>점수 정규화, 임계값 보정, 두 가지 증강은 목표에 못 미쳤다.</li>
<li>사전 등록한 기준에 따라 분석 논문으로 전환한다.</li></ul><h2>다음 단계</h2><ul><li>12/21: 점수 최댓값의 위치 분석 (Figure 1)</li><li>이후 분석 논문 초안</li></ul></div>
<div><h2>한계</h2><ul><li>조건당 정상 이미지가 54~59장이라 CI가 넓다. 효과가 없다고 단정할 수는 없다.</li>
<li>can은 regular에서도 기준선이 거의 동작하지 않는다 (AUROC 60.8%).</li><li>사전 등록한 A+C 조합은 실행하지 않았다.</li>
<li>기준 모델 하나, 데이터셋 하나에서 얻은 결과다.</li></ul></div></div>''', f'코드와 결과 표: {URL}')
    css = f'''@page{{size:1280px 720px;margin:0}}*{{box-sizing:border-box}}body{{margin:0;font-family:"Noto Sans CJK KR";color:{INK};word-break:keep-all}}
section{{width:1280px;height:720px;padding:46px 70px 0;position:relative;break-after:page;overflow:hidden}}section:last-child{{break-after:auto}}
h1{{font-size:35px;line-height:1.3;margin:0 0 22px}}h2{{font-size:27px;margin:0 0 14px}}h2:not(:first-child){{margin-top:30px}}
ul{{margin:0;padding-left:26px;font-size:25px;line-height:1.5}}li{{margin-bottom:14px}}.gap{{margin-top:30px}}.lead{{font-size:22px;margin:0 0 20px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:64px;margin-top:20px}}img{{display:block;height:540px;margin:0 auto}}
table{{border-collapse:collapse;width:100%;font-size:22px}}th,td{{padding:19px 12px;text-align:right;border-bottom:1px solid {GRID};font-variant-numeric:tabular-nums}}
th{{font-size:19px;border-bottom:2px solid {INK};vertical-align:bottom}}th:first-child,td:first-child,.l th,.l td{{text-align:left}}small{{font-size:.8em;color:{MUTE}}}
.l td{{padding:22px 12px}}.t td{{padding:10px 12px}}.key{{font-size:18px;margin:8px 0 0}}.key i{{display:inline-block;width:14px;height:14px;border-radius:7px;margin:0 8px 0 0}}.key i+i,.key i:nth-child(2){{margin-left:26px}}
footer{{position:absolute;left:70px;right:70px;bottom:24px;font-size:14px;color:{MUTE};display:flex;justify-content:space-between;gap:30px}}
.cover{{display:flex;align-items:center}}.cover h1{{font-size:68px;margin:6px 0 14px}}.k{{font-size:22px;color:{MUTE};margin:0}}.sub{{font-size:30px;margin:0 0 70px}}.who{{font-size:21px;line-height:1.7;color:{MUTE}}}'''
    return page('Under the Spotlight 발표자료', css, ''.join(S))


def summary(d, ver):
    b, v, full, o, p = d
    dl, sp = b.loc['spotlight - regular'], b.loc['spotlight']
    names = [('regular', 'regular (기본 조명)'), ('overexposed', 'overexposed (과노출)'), ('underexposed', 'underexposed (저노출)'), ('shift_1', 'shift_1 †'),
             ('shift_2', 'shift_2 †'), ('shift_3', 'shift_3 †'), ('global_exposure', '전역 노출 그룹 (over+under)'), ('spotlight', '국소 조명 그룹 (shift_*) †'), ('all_lighting', '전체 조명 †')]
    t1 = ''.join(f'<tr class="{"g" if i > 5 else ""}"><td>{n}</td><td>{int(b.loc[c, "n_categories"])}</td><td>{int(b.loc[c, "n_good"])}/{int(b.loc[c, "n_bad"])}</td>'
                 f'<td>{lv(b.loc[c], "fpr_r95")}</td><td>{lv(b.loc[c], "auroc")}</td></tr>' for i, (c, n) in enumerate(names))
    lab = {'control_norm': ('대조군 1', '이미지별 점수 정규화'), 'c2': ('C v1 (C-2)', '조명 인지 임계값 맵'), 'globalaug': ('대조군 2', '전역 밝기 증강 재학습'), 'spotlightaug': ('A v1', '스포트라이트 증강 재학습')}
    t2 = ''
    for m, r in v.iterrows():
        s = full[m].loc['spotlight']
        ok = lambda x: '충족' if x else '미달'
        t2 += (f'<tr><td>{lab[m][0]}<br><small>{lab[m][1]}</small></td><td>{s.fpr_r95_base * 100:.1f} → {s.fpr_r95_method * 100:.1f}</td><td>{fmt(verdict(r.label, 3))}<br><small>{ok(r.fpr_goal_met)}</small></td>'
               f'<td>{fmt(verdict(r.label, 5))}</td><td>{fmt(verdict(r.label, 8))}<br><small>{ok(r.guardrail_met)}</small></td><td><b>{r.verdict}</b></td></tr>')
    q = lambda r, k: o.loc[(r, 'spotlight'), k]
    a = v.loc['spotlightaug']
    body = f'''<p class="h">김배호 · 1102678002 · Under the Spotlight · {URL} ({ver})</p><h1>국소 조명에서 오탐이 늘고, 시험한 네 방법은 목표에 미치지 못했다</h1>
<p class="h">SuperADD 기준선 · MVTec AD 2 test_public · vial 제외 7개 범주 macro · 괄호는 95% 부트스트랩 CI</p>
<h2>1. 기준선: 조명별 이미지 단위 성능</h2><table><tr><th>조건</th><th>범주 수</th><th>정상/불량 장수</th><th>FPR@R95 (%) ↓</th><th>AUROC (%) ↑</th></tr>{t1}</table>
<p>국소 조명 그룹의 FPR@R95는 regular보다 {fmt(base('spotlight - regular', 'fpr_r95'))} %p 높다. AUROC 차이는 {fmt(base('spotlight - regular', 'auroc'))} %p로 CI가 0을 포함한다.</p>
<p class="n">FPR@R95: 범주별 전체 불량 이미지의 recall이 0.95가 되는 임계값에서 잰 정상 이미지 오탐률. † sheet_metal은 링 조명.</p>
<h2>2. 판정: 기준선 대비 변화</h2><table><tr><th>방법</th><th>국소 조명 FPR@R95<br>기준선 → 방법 (%)</th><th>국소 조명<br>ΔFPR@R95 (%p) ↓</th><th>국소 조명<br>ΔAUROC (%p) ↑</th><th>regular ΔSegF1<br>bad-only (pt) ↑</th><th>판정</th></tr>{t2}</table>
<p>재학습 두 건은 8개 범주 모두 끝났다. 국소 조명 FPR@R95에서 A v1과 대조군 2의 차이는 {fmt(verdict(a.label, 6))} %p로, 스포트라이트 구조를 넣은 이득은 확인되지 않았다.</p>
<p class="n">사전 등록 기준: 국소 조명 ΔFPR@R95 ≤ −10%p 그리고 regular ΔSegF1 ≥ −1pt이면 계속, 아니면 분석 논문으로 전환. A+C 조합은 실행하지 않았다.</p>
<h2>3. 오라클: 조명별 임계값의 상한</h2><p>테스트 라벨로 조명별 임계값을 최적화하면 국소 조명 FPR@R95가 {sg(q('oracle_budget', 'observed'))[1:]}%p 내려가지만, 조명 라벨을 무작위로 섞어도 평균 {sg(q('oracle_budget', 'null_mean'))[1:]}%p 내려가 조명 정보에 의한 이득은 확인되지 않았다(단측 p={q('oracle_budget', 'p_one_sided'):.3f}).</p>
<p class="n">전체 recall 0.95 제약에서 오탐을 최소화한 규칙, 순열 1000회. 조건별 recall을 기준선과 같게 둔 규칙도 {sg(q('oracle_matched', 'observed'))}%p 대 {sg(q('oracle_matched', 'null_mean'))}%p(p={q('oracle_matched', 'p_one_sided'):.3f})로 같은 양상이다. 조건 안에서 recall 0.95를 맞춘 참고 규칙의 p={q('oracle_cond', 'p_one_sided'):.3f}은 다중 비교 보정 전 값이며, 8개 검정에 Bonferroni 보정을 하면 {q('oracle_cond', 'p_one_sided') * 8:.2f}이다. 오라클은 어떤 방법의 설정에도 쓰지 않았다.</p>
<h2>4. 다음 계획</h2><ul><li><b>방향:</b> 사전 등록 기준에 따라 분석 논문 "메모리 뱅크 이상탐지기가 국소 조명에서 실패하는 이유"로 전환</li>
<li><b>12/18:</b> 발표와 시연 (regular vs 국소 조명 정상 이미지 anomaly map 비교)</li><li><b>12/21:</b> 최댓값 점수 위치 분석(Figure 1), 이후 분석 논문 초안</li></ul>
<p class="n">출처: results/baseline_table.md, verdict_table.md, oracle_null.md</p>'''
    css = f'''@page{{size:A4;margin:11mm 14mm}}body{{margin:0;font:10.8px/1.5 "Noto Sans CJK KR";color:{INK};word-break:keep-all}}h1{{font-size:20.5px;margin:4px 0}}h2{{font-size:14px;margin:15px 0 5px}}
p{{margin:4px 0}}.h{{color:{MUTE}}}.n{{font-size:9.4px;color:{MUTE}}}small{{font-size:.86em;color:{MUTE}}}table{{width:100%;border-collapse:collapse}}
th,td{{text-align:right;padding:4.4px 5px;border-bottom:1px solid {GRID};font-variant-numeric:tabular-nums}}th{{font-size:9.8px;border-bottom:1px solid {INK};vertical-align:bottom}}th:first-child,td:first-child{{text-align:left}}.g{{background:#f0f4f7}}ul{{margin:0;padding-left:16px}}'''
    return page('조명 강건성 실험 결과 요약', css, body)


def page(title, css, body):
    return f'<!DOCTYPE html><html lang="ko"><meta charset="utf-8"><title>{title}</title><style>{css}</style><body>{body}</body></html>'


def pdf(html, out):
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / 'p.html'
        f.write_text(html)
        subprocess.run([shutil.which('google-chrome') or 'chromium', '--headless', '--disable-gpu', f'--user-data-dir={t}/c', '--no-pdf-header-footer',
                        f'--print-to-pdf={out}', str(f)], check=True, stderr=subprocess.DEVNULL)
    print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.2')
    a = ap.parse_args()
    d = load()
    pdf(slides(d, a.version), R / 'presentation.pdf')
    pdf(summary(d, a.version), R / 'summary_1page.pdf')
