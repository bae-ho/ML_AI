# Under the Spotlight

**국소 조명 변화에서 메모리 뱅크 이상탐지기(SuperADD)의 오탐지 진단과 감소**
— 대학원 「기계학습과 인공지능」 텀프로젝트 (데이터: MVTec AD 2)

## 목표

주 목표: 국소 조명 그룹 FPR@R95를 10%p 이상 낮추고, regular 조명 SegF1 하락은 1pt 이내로 유지한다. 10%p 미만이거나 보호지표가 깨지면 '메모리 뱅크 이상탐지기가 국소 조명에서 실패하는 이유' 분석 논문으로 전환한다.

## 출처와 라이선스

- 기준 모델 코드: **[LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD) @ `44cf251`**
  ([arXiv:2605.14808](https://arxiv.org/abs/2605.14808)). `superadd/`에 원본을 그대로 넣었다. 첫 커밋은 수정 없는 원본이다.
  이후 바꾼 내용은 아래 [원본 대비 변경 사항](#원본-대비-변경-사항)에 정리했다.
- SuperADD는 [SuperAD](https://github.com/Summerdayhurricane/SuperAD)(Zhang et al.)를 바탕으로 만들어졌다. Built with DINOv3.
- **라이선스: CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International).
  원본 [`LICENSE`](LICENSE)를 수정하지 않고 저장소 루트와 [`superadd/LICENSE`](superadd/LICENSE)에 두었다.
  비상업적 용도로만 쓸 수 있다. 원본 [`NOTICE`](superadd/NOTICE)와 [`third_party_licenses/`](superadd/third_party_licenses/)도 그대로 유지했다.
- DINOv3 가중치에는 Meta의 별도 DINOv3 라이선스가 적용되며(원본 `NOTICE` 참고), 이 저장소에는 포함하지 않는다.

## 폴더 구조

```
superadd/    원본 SuperADD 코드와 재현용 수정 (아래 표)
configs/     재현 설정 (bad-only / 정상 이미지 포함)
eval/        새 평가 코드 (고정 검출률 오탐지율, 조명별 AUROC, 부트스트랩 CI; 2단계)
scripts/     실행 스크립트
results/     작은 표(csv/md)와 실행 로그만
demo/        시연 그림과 백업 영상 (scripts/demo.py로 생성)
```

## 원본 대비 변경 사항

| 파일 | 변경 | 이유 |
|---|---|---|
| `superadd/tracks/industrial/src/industrial/model.py` | `dict.pop` + `astype(np.float32, copy=False)` | walnuts 학습 시 RAM 부족(OOM) 해결 |
| `superadd/utils/industrial/paths.py` | 환경변수 `SUPERADD_CONFIG`로 설정 파일 선택 | `configs/`의 설정을 쓰기 위해. 변수가 없으면 원본처럼 `superadd/config.json`을 사용 |
| `configs/*.json` (신규) | 원본 `config.json`에서 `test_split`, `results_dir`, `evaluate_good_images`만 변경 | 재현 설정 |

**OOM 패치는 결과 수치에 영향을 주지 않는다.** 메모리 복사만 줄일 뿐 같은 float32 값으로 같은 연산을 한다.
실제로 walnuts만 패치 후 재학습했고(나머지 7개는 원본 코드로 학습), 8개 범주 모두 논문 Table 1의 수치와 일치했다.

## 설치

재현에 쓴 환경: Ubuntu, RTX 4090, Python 3.11, PyTorch 2.11.0 + CUDA 12.8 wheel.

```bash
# (권장) 재현에 실제로 쓴 conda 환경
conda env create -f environment.yml
conda activate spotlight
pip install -e superadd/utils -e superadd/tracks/industrial

# (대안) 원본의 uv export 목록으로 pip 설치
pip install -r requirements-lock.txt
```

원본 방식(`cd superadd && uv sync --all-packages`)도 그대로 쓸 수 있다.

## 데이터와 가중치

1. **MVTec AD 2**: <https://www.mvtec.com/company/research/datasets/mvtec-ad-2> 에서 받는다(약 31 GB).
   `superadd/data/mvtec_ad_2/`에 두거나 심볼릭 링크를 건다.
   ```bash
   ln -s /path/to/mvtec_ad_2 superadd/data/mvtec_ad_2
   ```
   다른 곳에 둘 경우 `configs/*.json`의 `datasets_dir`를 절대경로로 바꾼다.
   설정 안의 상대경로는 `superadd/` 기준으로 해석된다.
2. **DINOv3 ViT-H+/16** (`dinov3_vith16plus_pretrain_lvd1689m-*.pth`, 3.2 GB):
   [Meta 공식 페이지](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)에서 받아 `superadd/weights/`에 둔다(`dino_weights_dir`).

데이터셋, 가중치, 메모리 뱅크(`superadd/models/*.npz`, 범주당 2 GB)는 `.gitignore`로 제외되어 있다.

## 재현

### 표만 다시 만들기 (GPU, 데이터셋, 가중치 필요 없음)

이미지 점수와 픽셀 집계 csv가 `results/`에 들어 있어서, clone한 뒤 아래만 실행하면 된다. numpy, pandas, scipy만 쓴다.

```bash
git clone https://github.com/bae-ho/ML_AI.git && cd ML_AI
pip install numpy==2.4.4 pandas==3.0.2 scipy==1.17.1    # 위 conda 환경을 쓰면 생략
sha256sum -c results/SHA256SUMS                          # 입력 csv, 환경, 설정 파일 확인
python -m eval.baseline_table                            # → results/baseline_table.csv / .md
git diff --stat results/                                 # 아무것도 나오지 않으면 커밋된 표와 같다
```

2026-12-21에 새 폴더에 clone해 확인했다. 위 pip 방법과 `environment.yml` 환경(설치 약 9분, 7.7 GB) 모두에서 `baseline_table.csv`와 `.md`가 커밋된 파일과 바이트까지 같았다. `requirements-lock.txt`와 uv 방법은 이번에 확인하지 않았다.

같은 방법으로 다시 만들 수 있는 표: `eval.same_category`, `eval.segf1_table`, `eval.compare`, `eval.verdict`, `eval.oracle_threshold`, `eval.oracle_null`, 그리고 `scripts/make_paper_numbers.py`(논문 수치 묶음 [results/paper_numbers.md](results/paper_numbers.md)).
`scripts/make_review_response.py`도 csv만으로 되지만 matplotlib, opencv, torch가 더 필요하다.
저장된 맵과 데이터셋이 필요한 것: `eval.image_scores`, `eval.topk_scores`, `eval.pixel_counts`, `eval.pixel_auroc`, `eval.spotlight_peak`, `eval.spotlight_zones`, `scripts/make_figure1.py`.
GPU가 필요한 것: 아래 기준선 재현, `scripts/extract_superadd.py`, 재학습, `scripts/measure_efficiency.py`.

### 시드, 환경, 설정 파일

| 항목 | 위치 / 값 |
|---|---|
| 평가 시드 | `20261208` (모든 부트스트랩, 순열 검정, 합성 조명의 기본값. 범주와 재표집 단위마다 `default_rng([시드, 단위, 범주 번호])`로 나눈다) |
| 부트스트랩 횟수 | B = 2000 (픽셀 AUROC는 1000), 순열 1000 |
| 학습 시드 | `np.random.seed(42)`, 범주마다 다시 설정 (원본 `train.py`), 합성 조명 증강은 `default_rng(0)` |
| 환경 | [`environment.yml`](environment.yml) (conda, 실제 사용), [`requirements-lock.txt`](requirements-lock.txt) (pip) |
| 기준선 설정 | [`configs/superadd_test_public_badonly.json`](configs/superadd_test_public_badonly.json) (논문 설정), [`..._withgood.json`](configs/superadd_test_public_withgood.json) (정상 포함) |
| 방법 설정 | [`configs/superadd_spotlightaug.json`](configs/superadd_spotlightaug.json) (A v1), [`configs/superadd_globalaug.json`](configs/superadd_globalaug.json) (대조군 2), [`configs/c2_beta_baseline.json`](configs/c2_beta_baseline.json) (C-2 β) |
| 설정 선택 | 환경변수 `SUPERADD_CONFIG` |
| 체크섬 | [`results/SHA256SUMS`](results/SHA256SUMS): 주요 csv, 환경 파일, 설정 파일, 리뷰 대응 산출물과 코드, 요약 PDF와 생성 스크립트. 저장소 루트에서 `sha256sum -c results/SHA256SUMS` |

`industrial` 패키지를 다른 SuperADD 폴더에서 이미 editable로 설치했다면 그쪽 코드가 실행된다. `pip list --editable`로 이 저장소의 `superadd/`를 가리키는지 확인하거나, `PYTHONPATH=superadd/utils:superadd/tracks/industrial/src`를 앞에 붙인다.

### 추론 효율 ([results/efficiency.csv](results/efficiency.csv))

RTX 4090 1장(GPU 1, 전력 제한 300 W), 배치 1, 범주마다 30장(워밍업 3장 제외). 시간 측정용 추론이며 정확도 수치는 바꾸지 않는다.

| 해상도 (범주) | 지연 p50 / p95 (초/장) | 최대 GPU 메모리 할당 / 예약 (GiB) | 모델 로딩, 캐시 비움 / 있음 (초) | 메모리 뱅크 |
|---|---:|---:|---:|---:|
| 2448×2048 (rice) | 2.17 / 2.19 | 8.55 / 11.23 | 5.5 / 4.4 | 2.05 GB |
| 2232×1024 (can) | 0.70 / 0.71 | 6.96 / 7.64 | 5.5 / 4.4 | 2.05 GB |

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
SUPERADD_CONFIG=$PWD/configs/superadd_test_public_withgood.json python scripts/measure_efficiency.py --category rice
```

## 기준선 재현

```bash
CUDA_VISIBLE_DEVICES=0 scripts/train.sh   # 8개 범주 메모리 뱅크 생성 → superadd/models/

# (A) 논문 재현: bad-only
CUDA_VISIBLE_DEVICES=0 scripts/test.sh configs/superadd_test_public_badonly.json
# (B) 정상 이미지 포함
CUDA_VISIBLE_DEVICES=0 scripts/test.sh configs/superadd_test_public_withgood.json
```

### 두 설정의 차이 (중요)

- **논문 재현(AUROC₀.₀₅ 83.93 / SegF1 62.61)은 bad-only 설정**(`evaluate_good_images: false`)으로 나온 수치다.
  결함 이미지만 평가에 넣는 원본 기본 동작이며, 논문 Table 1과 같은 조건이다.
- **교수님 요구 지표(고정 검출률에서의 오탐지율, 이미지 단위 AUROC)를 계산하려면 정상 이미지를 포함한 설정**(`evaluate_good_images: true`)이 필요하다.
  오탐지율은 정상 이미지에서만 정의되고, 이미지 단위 AUROC에는 정상/결함 이미지가 모두 있어야 하기 때문이다.
  bad-only 설정은 정상 이미지(test_public 379장)를 아예 추론하지 않는다.
- 원본 `test.py`가 출력하는 AU와 F1은 둘 다 **픽셀 단위** 지표다(AU = 픽셀 partial AUROC, `max_fpr=0.05`; F1 = 이진화 맵의 픽셀 F1).
  이미지 단위 지표는 `eval/`에서 따로 계산한다(2단계).
- 원본 `test.py`는 예측 맵을 파일 이름만으로 저장하므로, 정상 이미지 포함 설정에서는 정상 맵이 이름이 같은 결함 맵에 덮어쓰인다(예: `good/000_regular` → `bad/000_regular`).
  이미지별 점수는 이 출력 파일 대신 good/bad를 나눠 저장한 맵에서 구해야 한다(2단계에서 처리).

### 결과 (test_public, RTX 4090)

| 범주 | (A) bad-only AUROC₀.₀₅ | (A) SegF1 | (B) +정상 AUROC₀.₀₅ | (B) SegF1 |
|---|---:|---:|---:|---:|
| can | 51.61 | 0.00 | 51.44 | 0.00 |
| fabric | 84.20 | 93.74 | 85.96 | 93.71 |
| fruit_jelly | 81.19 | 54.68 | 81.67 | 54.67 |
| rice | 96.11 | 73.31 | 96.19 | 73.28 |
| sheet_metal | 93.18 | 59.54 | 93.99 | 59.54 |
| vial | 82.59 | 64.77 | 84.09 | 64.49 |
| wallplugs | 92.53 | 79.16 | 92.00 | 64.96 |
| walnuts | 90.03 | 75.69 | 90.92 | 75.05 |
| **평균** | **83.93** | **62.61** | **84.53** | **60.71** |

(A)의 평균과 범주별 수치는 논문 Table 1과 일치한다. 원본 CSV는 [`results/superadd_test_public_badonly.csv`](results/superadd_test_public_badonly.csv)와 [`results/superadd_test_public_withgood.csv`](results/superadd_test_public_withgood.csv)에, 실행 로그는 [`results/logs/`](results/logs/)에 있다.
로그에서 `test_private` 처리가 중간에 끊긴 것은 의도한 것이다. private 분할은 정답이 공개되지 않아 실행하지 않았다.

## 조명 조건별 이미지 단위 평가 (`eval/`)

```bash
# 1) good/bad 를 분리한 anomaly map 추출 (원본 test.py 는 good 맵을 덮어쓰므로 별도 스크립트 사용)
SUPERADD_CONFIG=configs/superadd_test_public_withgood.json \
    python scripts/extract_superadd.py --out superadd/outputs/maps_split
# 2) 이미지 점수 = anomaly map 최댓값 (정규화 없음) → results/superadd_image_scores.csv
python -m eval.image_scores superadd/outputs/maps_split results/superadd_image_scores.csv
# 3) 기준선 표 → results/baseline_table.csv / .md
python -m eval.baseline_table            # --boot 2000 --seed 20261208 (기본값)
# 4) 보호지표: 조명 조건별 픽셀 SegF1 (원본 test.py와 같은 계산) → results/segf1_table.csv / .md
SUPERADD_CONFIG=configs/superadd_test_public_withgood.json \
    python -m eval.pixel_counts superadd/outputs/maps_split results/superadd_pixel_counts.csv
python -m eval.segf1_table
# (참고) 조명 변화의 공간 불균일도 → results/lighting_nonuniformity.csv
python scripts/lighting_nonuniformity.py superadd/data/mvtec_ad_2 results/lighting_nonuniformity.csv
```

- **FPR@R90/R95**: 범주마다 그 범주의 불량 이미지 전체(모든 조명)에서 recall 0.90/0.95가 되는 임계값을 하나 정한다. 같은 임계값을 모든 조명 조건의 정상 이미지에 적용한다.
- **AUROC**: 같은 조건(또는 그룹)에 속한 정상/불량 이미지로 계산하는 이미지 단위 AUROC.
- **주 지표는 FPR@R95**, 보조 지표는 FPR@R90과 AUROC.
- 지표는 범주별로 계산하고, 전체 수치는 범주별 값의 macro 평균이다. **주 수치는 vial을 뺀 7개 범주 macro**이며, 조명 그룹 간 비교(Δ) 표도 7개 범주 기준이다. vial은 별도 행으로 보고하고, 8개 범주 macro는 부록에 둔다.
- can은 regular 조명에서도 FPR@R95 83.3%, AUROC 60.8%(픽셀 SegF1 0.00)로 기준선이 조명과 무관하게 거의 동작하지 않는다. 그래서 can을 뺀 국소 조명 그룹 행을 참고로 함께 둔다.
- **95% CI**: 퍼센타일 부트스트랩(B=2000, 시드 고정). 단일 조명 칸은 이미지 단위로 재표집한다. 조명 그룹, 전체 조명, 조명 간 차이는 scene 단위(클러스터)로 재표집한다. 같은 scene이 여러 조명으로 촬영되어 있기 때문이다.
- **조명 그룹**:
  - 전역 노출 = overexposed + underexposed (노출 시간만 변경)
  - 국소 조명(spotlight) = shift_1~4 (추가 광원). sheet_metal의 shift는 스포트라이트가 아니라 두 번째 링 조명이라 표에 †로 표시하고, sheet_metal을 뺀 행을 따로 둔다.
  - 근거: MVTec AD 2 논문 Sec. III-C/E, Table VI
- `results/lighting_nonuniformity.csv`: 같은 scene의 regular 이미지 대비 밝기 비율이 공간적으로 얼마나 고르지 않은지(`ratio_cv`)를 이미지마다 측정한 값.

### 기준선 결과 요약 (7개 범주 macro, [results/baseline_table.md](results/baseline_table.md))

| 비교 | ΔFPR@R95 (%p) | ΔAUROC (%p) |
|---|---:|---:|
| 국소 조명 − regular | +15.3 [+5.6, +28.3] | −3.4 [−8.5, +1.8] |
| 전역 노출 − regular | +5.7 [−4.4, +13.1] | −2.3 [−5.2, +0.4] |

**보호지표 기준값**: regular 조명 SegF1 (bad-only = 논문 설정, 7개 범주 macro) = **61.85**
([results/segf1_table.md](results/segf1_table.md)).
- 원본 test.py와 같은 방법(1/4 평가 그리드, 범주별 픽셀 풀링)으로 계산했다. 8개 범주 · 전체 조명으로 계산하면 62.61로, 논문과 같다.
- SegF1은 픽셀을 풀링하므로 결함 면적이 큰 소수의 이미지가 값을 좌우한다(예: fabric regular에서는 한 이미지가 TP의 99%). 그래서 부트스트랩 CI가 넓고 비대칭이다.
- 방법을 비교할 때는 같은 이미지에서 기준선과의 차이(Δ)로 판단한다.

**같은 범주로 비교 (탐색 분석, [results/same_category.md](results/same_category.md), `python -m eval.same_category`).** 위 표에서 fruit_jelly는 shift_1만 있어 조건마다 범주 구성이 다르다. 모든 조명 조건이 있는 6개 범주(can, fabric, rice, sheet_metal, wallplugs, walnuts)와, 여기서 sheet_metal을 뺀 5개 범주로 다시 계산했다.

| 비교 (ΔFPR@R95, %p) | 7개 범주 | 6개 범주 | 5개 범주 |
|---|---:|---:|---:|
| 국소 조명 − regular | +15.3 [+5.6, +28.3] | +14.6 [+4.9, +29.2] | +15.8 [+5.3, +32.9] |
| 전역 노출 − regular | +5.7 [−4.4, +13.1] | +1.6 [−7.9, +9.4] | +1.9 [−9.5, +11.3] |

범주를 맞춰도 국소 조명에서만 오탐지율이 오른다. 증가는 wallplugs(+30.0), rice(+19.0), can(+16.7), walnuts(+13.3)에서 크고 fabric은 0이다. 범주별 CI는 넓다. 6개 범주에서도 국소 조명 ΔFPR@R95가 −10%p에 이르는 방법은 없다.

AUROC는 유지, FPR만 증가 → C 먼저

- **모듈 A: 조명 증강 (파라메트릭 스포트라이트 증강).** 학습 시 국소 조명을 합성해 표현을 조명에 강하게 만드는 방법.
- **모듈 C: 조명 인지 임계값 (illumination-aware threshold).** 조명 조건에 따라 판정 기준(점수 기준선)을 조정하는 방법.
- **모듈 B:** 제안서 단계에서 범위에서 제외.
- **단순 대조군:** 전역 밝기 증강 (A의 대조군), 이미지별 점수 정규화 (C의 대조군). 세부 사항은 아래 사전 등록에 있다.
- 원본 SuperADD는 이미 전역 밝기 증강 ×U(0.8, 1.2)를 쓴다. 그래서 전역 밝기 대조군은 그 위에 A v1과 세기 예산이 같은 균일 이득을 더하는 방식으로 정의했다.

## 사전 등록: 대조군 1, C-2, 전역 밝기 대조군, A v1 (실행 전에 고정, 2026-12-08)

아래 값은 C-2 피팅과 재학습을 **실행하기 전에** 고정했다. test_public은 평가에만 쓰고, 테스트 이미지의 조명 라벨은 표를 나눌 때만 쓴다.

**대조군 1: 이미지별 점수 정규화** (`eval/image_scores.py --norm robust_z`). 이미지 점수 = (max A − median A) / (1.4826·MAD A). 파라미터가 없다. 결과는 [results/compare_control_norm.md](results/compare_control_norm.md).

**합성 조명 생성기** (`superadd/utils/industrial/synthetic_lighting.py`). C-2 피팅과 A v1, 전역 밝기 대조군이 같은 코드와 같은 범위를 쓴다. 조명 변화는 곱셈 이득장 G(x)로 표현한다: I' = clip(I·G, 0, 1).

| 종류 | 파라미터 (균등분포) |
|---|---|
| 스포트라이트 | 개수 1–2, 중심 이득 1.3–2.5, 가우시안 장축 σ = 짧은 변의 0.08–0.30, 단축/장축 비 0.5–1.0, 중심 위치와 방향은 균등 |
| 그라디언트 | 양끝 밝기비 1.3–2.5, 방향 0–2π, log 이득의 평균은 0 |
| 노출 (C-2 피팅에만 사용) | 전역 이득 0.7–1.4 (log 균등) |

범위는 MVTec AD 2 논문의 추가 광원 설명(하이라이트, 불균일 조명, 밝기 그라디언트, 노출 시간 변화)을 바탕으로 넓게 잡았다. 테스트 이미지 측정값에 맞춘 것이 아니다.

**C-2: 조명 인지 임계값 맵** (`superadd/utils/industrial/illumination.py`, `scripts/c2_*.py`)
- 조명 추정은 이미지만으로 한다. L = 저역통과(σ = 평가 그리드 짧은 변/16)한 log 휘도. 범주별 train 정상 이미지에서 μ(x)와 q(x)(|L−μ|의 픽셀별 95 백분위)를 구한다. 편차는 D(x) = max(0, |L−μ| − q).
- 임계값 맵은 t(x) = thr·(1+β·D(x))이다. 이것은 A' = A/(1+βD)를 원래 임계값과 원래 후처리로 이진화하는 것과 같다. 이미지 점수 = max A'.
- β 피팅에는 validation 정상 이미지와, 각 이미지의 합성 변형 6개(스포트라이트 2, 그라디언트 2, 노출 2, seed 20261208)를 쓴다. β 후보는 {0, 0.5, 1, 2, 4, 8, 16, 32}. 합성 변형 점수의 95 백분위가 깨끗한 validation 점수의 95 백분위 이하가 되는 가장 작은 β를 고른다. 그런 β가 없으면 차이가 가장 작은 β를 고른다.
- 다른 설계(C-1, C-3)는 실행하지 않는다.

**재학습 (이미지 수는 그대로, 입력에 적용, 기존 밝기 증강 ×U(0.8,1.2)는 유지)**
- **A v1** (`configs/superadd_spotlightaug.json`): train 이미지마다 p=0.5로 스포트라이트 또는 그라디언트(각 1/2)를 적용한다.
- **전역 밝기 대조군** (`configs/superadd_globalaug.json`): A v1과 같은 방식으로 이득장을 뽑은 뒤, 같은 세기 예산(mean |log G|)을 가진 공간 균일 이득으로 바꿔 적용한다. A v1과의 차이는 공간 구조뿐이다.
- **A+C**: A v1 메모리 뱅크로 C-2 β를 다시 피팅한다(같은 합성 세트, 같은 기준).

**판정 기준**: 국소 조명 그룹 ΔFPR@R95(7개 범주 macro, 기준선 대비 paired) ≤ −10%p 그리고 regular SegF1 bad-only Δ ≥ −1pt이면 계속, 아니면 분석 논문으로 전환한다. 정상 포함 SegF1은 모니터링만 한다.

### 판정 결과

A v1과 전역 밝기 대조군 재학습은 8개 범주 모두 끝났다(2026-12-16). 사전 등록 기준을 만족한 방법은 없다: [results/verdict_table.md](results/verdict_table.md), 범주별 수치는 [results/retrain_by_category.md](results/retrain_by_category.md).

### 오라클 임계값의 순열 검정 (`python -m eval.oracle_null`, [results/oracle_null.md](results/oracle_null.md))

조명별 오라클 임계값의 이득은 조명 라벨을 무작위로 섞었을 때와 비슷하다(주 규칙 p=0.433, 0.452). 참고 규칙(조건 안 recall 0.95)의 국소 조명 **p=0.043은 다중 비교 보정 전 값이다.** 표의 8개 검정에 Bonferroni 보정을 하면 0.34로 유의하지 않으므로, 조명 정보의 이득을 보이는 근거로 쓰지 않는다.

## 탐색 분석: 최댓값 위치와 스포트라이트 영역 (Figure 1, 사전 등록 밖)

**탐색 분석이다.** 위 사전 등록(2026-12-08)에 없던 분석이고, 판정에 쓰지 않는다. 아래 정의는 최댓값 위치를 계산하기 **전에** 고정했다(2026-12-21, 이 절만 먼저 커밋).

질문: 국소 조명(shift_1~3) 정상 이미지에서 anomaly map 최댓값 위치가 스포트라이트 영역 안에 있는가?

- **스포트라이트 영역**: 비율 R(x) = blur(I_shift) / max(blur(I_regular), 10) **≥ 1.25**인 픽셀(밝아진 쪽만). 같은 scene의 regular 정상 이미지와 비교한다. 흐리게 하는 방법은 `scripts/lighting_nonuniformity.py`와 같다(회색조, 1/8 해상도, 가우시안 σ = 8 px). 분모 하한 10은 어두운 배경의 잡음이 비율을 키우지 않게 하기 위한 것이다. R을 맵 크기(1/4)로 선형 보간한 뒤 자른다.
- **최댓값 위치**: 저장된 맵(float16)의 최댓값 픽셀. 같은 값이 여러 개면 그중 영역 안에 있는 비율을 쓴다.
- **무작위 기대값**: 영역이 이미지에서 차지하는 면적 비율. 영역이 없는 이미지도 빼지 않는다(관측 0, 기대 0).
- **위치 참고값**: 같은 scene의 regular 맵 최댓값 위치가 그 shift 영역 안에 있는 비율. 최댓값이 원래 물체 위에 몰리는 효과를 가늠하기 위한 것이다.
- **오탐**: 이미지 점수 ≥ 범주별 FPR@R95 임계값(기준선 표와 같은 임계값).
- **집계**: 범주별 이미지 평균, 7개 범주 macro(vial 제외, vial은 별도 행). 오탐/비오탐으로 나눈 macro는 해당 이미지가 있는 범주만 평균한다.
- **95% CI**: scene 단위 퍼센타일 부트스트랩(B=2000, 시드 20261208). 임계값은 고정한다.
- **민감도**: 기준 1.1과 1.5, 그리고 양방향(R ≥ 1.25 또는 R ≤ 0.8).
- **그림 예시 선택 규칙**: sheet_metal(두 번째 링 조명)과 vial을 뺀 오탐 이미지 중 영역 면적이 5~50%인 것에서, 점수/임계값이 가장 큰 순서로 서로 다른 범주에서 영역 안 2장, 영역 밖 1장.

### Figure 1 보강: 영역 안 / 경계 띠 / 그 밖 (탐색 분석, 정의 고정 2026-12-21)

아래 정의는 세 구역 분류와 거리를 계산하기 **전에** 고정했다. 다만 위의 "영역 안/밖" 결과와 그림 예시 3장은 이미 본 뒤에 정한 것이다. 영역 정의(1.25배)는 그대로다.

- **경계 띠**: 영역 바깥이면서 영역까지의 유클리드 거리가 **N = 16 맵 픽셀**(원본 64 px) 이하인 곳. N은 영역을 만들 때 쓴 가우시안 흐림의 1σ(1/8 해상도의 8 px = 원본 64 px)와 같다. 흐림 때문에 경계 위치가 그만큼 불확실하기 때문이다. 민감도는 N = 8, 32.
- **세 구역**: 영역 안 / 경계 띠 / 그 밖. 무작위 기대값은 각 구역의 면적 비율이다. 영역이 없는 이미지는 세 구역으로 나누지 않고 별도 칸에 장수만 적는다. 그래서 이 표의 비율은 **영역이 있는 이미지만**의 비율이고, macro는 그런 이미지가 있는 범주(vial 제외)의 평균이다.
- **최댓값 위치의 거리**: 같은 scene의 regular 맵 최댓값과 국소 조명 맵 최댓값 사이의 거리(맵 픽셀, 중앙값). 최댓값 픽셀이 여러 개면 가장 가까운 쌍을 쓴다. 영역 유무와 무관하게 모든 이미지에 계산한다.
  - 비교 기준 1(무작위): regular 최댓값에서 이미지의 임의 위치까지 거리의 중앙값.
  - 비교 기준 2(전역 노출): 같은 scene의 regular와 over/underexposed 최댓값 사이의 거리.
  - 가까움 = 거리 16 맵 픽셀 이하인 비율. 무작위 기대값은 regular 최댓값에서 16 픽셀 이내인 면적 비율.
  - 보조: 국소 조명 최댓값 위치에서 regular 맵 값의 백분위(100에 가까우면 원래도 높던 곳).
- **집계**: 거리와 백분위는 범주별 중앙값, macro는 그 평균. CI는 위와 같은 scene 부트스트랩(B=2000, 시드 20261208).

### Figure 1 결과

**결과** ([results/figure1.md](results/figure1.md), [figure1.pdf](results/figure1.pdf)): 7개 범주 macro 관측 7.9% [2.4, 15.1], 무작위 기대 4.0%, 차이 +4.0%p [−1.5, +11.4]. 최댓값이 스포트라이트 영역에 몰린다는 근거는 없다. 7개 범주 167장 중 96장은 1.25배를 넘는 영역이 아예 없어, 이 정의로 답할 수 있는 범위도 좁다.

보강 결과: 영역이 있는 71장(4개 범주 macro)에서 영역 안 15.7%(기대 8.3%), 경계 띠 4.5%(기대 4.9%), 그 밖 79.8%(기대 86.8%)로, 모두 기대와의 차이의 CI가 0을 포함한다. 반면 최댓값 위치 자체는 국소 조명에서 크게 옮겨 간다: regular 최댓값과의 거리 중앙값이 국소 조명 170 px, 전역 노출 11 px(차이 +159 px [+98, +229], 맵 픽셀).

계산 후 조정한 것은 그림 예시 하나다. "영역 안" 조건을 만족하는 범주가 can뿐이어서 영역 안 1장(can), 밖 2장(walnuts, wallplugs)을 썼다. 영역 정의와 집계는 바꾸지 않았다.

```bash
python -m eval.spotlight_peak      # 저장된 맵만 사용 → results/figure1_images.csv, figure1_summary.csv
python -m eval.spotlight_zones     # 세 구역과 최댓값 거리 → results/figure1_zones_images.csv, figure1_zones_summary.csv
python scripts/make_figure1.py     # → results/figure1.pdf, .png, .md
python scripts/make_figure1_en.py  # 논문용 영어판 (5.5×3.3인치) → results/figure1_en.pdf, .png
```

## 탐색 분석(리뷰 대응): 정의 (2026-12-21, 계산 전에 고정)

**모두 탐색 분석(리뷰 대응)이다.** 외부 리뷰를 받은 뒤 추가했고 사전 등록(2026-12-08)에 없으며, 판정에 쓰지 않는다. 재학습과 재추론은 하지 않고 저장된 맵과 점수만 쓴다. 이 절은 계산 전에 따로 커밋했다. 다만 기준선 표, 같은 범주 비교, 오라클 순열, Figure 1, 판정 표의 기존 결과는 이미 본 상태에서 정한 것이다. 결과는 [results/review_response.md](results/review_response.md) 하나에 모은다.

**공통.** 7개 범주 = vial 제외, 6개 범주 = 여기서 fruit_jelly도 제외(모든 조명 조건이 있는 범주), 8개 범주 = vial 포함. 국소 조명 = shift_1~3(vial은 shift_4 포함). 전체 수치는 범주별 값의 macro 평균. CI는 95% 퍼센타일 부트스트랩(B=2000, 시드 20261208)이고, 따로 적지 않으면 (범주, 라벨) 안에서 scene을 재표집하며 매 반복 임계값도 다시 정한다. 이미지는 점수 ≥ 임계값이면 불량으로 판정한다.

**1. 임계값과 recall**
- 달성 recall: 범주별 R95 임계값(모든 조명의 불량 전체로 정한 값) 이상인 불량 이미지 비율을 조명 조건과 그룹마다 계산한다.
- ΔFPR@R95(국소 − regular, 전역 노출 − regular, 국소 − 전역 노출)를 세 방식으로 비교한다. (가) 정상과 불량 scene을 재표집하고 매 반복 임계값을 재적합(기존 표와 같은 난수), (나) 같은 방식, 새 시드 20261221, (다) 임계값을 원자료 값으로 고정하고 재표집. (가)가 기존 표와 같은지 확인한다.
- FPR 곡선: 목표 recall 0.80~0.99, 0.01 간격, 국소 조명과 regular, 7개 범주 macro. 띠는 CI. 표는 0.90, 0.95, 0.99.

**2. 집계 방식.** 이미지 점수 = 저장된 맵(float16)의 상위 ceil(p·N)개 픽셀 평균, **p = 0.1%와 1%** (N = 맵 픽셀 수). 맵마다 같은 규칙을 쓰고 정규화는 없다. 임계값은 집계 방식마다 같은 규칙으로 다시 정한다. 최댓값과의 차이(Δ의 차이)는 같은 재표집에서 paired로 계산한다.

**3. 배포형 임계값**
- (a) `threshold.txt`(train의 1/8 정상 이미지에서 픽셀 점수 95 백분위 × 1.421)를 이미지 최댓값에 적용한다. 원본 코드의 이진화와 같이 **최댓값 > 임계값**이면 불량이다. 참고로 원본 후처리까지 거친 이진 맵에 픽셀이 하나라도 남는지로도 판정한다. 임계값이 고정이므로 CI는 평가 이미지의 변동만 담는다.
- (b) 범주와 라벨마다 scene을 무작위로 두 겹으로 나눈다(난수 `default_rng([20261208, 31, 범주 번호])`, 홀수면 첫 겹이 하나 더 많다). 한 겹의 불량(모든 조명)으로 R95 임계값을 정해 고정하고, 다른 겹의 정상과 불량에서 FPR과 recall을 잰다. 바꿔서 한 번 더 하고 두 값을 평균한다. 주 결과는 이 분할 하나다. CI는 겹 안에서 scene을 재표집한다. 보조로 무작위 분할 200개의 평균과 범위를 보인다. 여기서도 임계값에는 테스트 불량이 쓰이므로, 테스트 불량을 전혀 쓰지 않는 것은 (a)뿐이다.

**4. 오라클 순열.** 새 귀무분포는 (범주, 라벨, scene) 안에서 조명 라벨을 섞는다. scene마다 조건별 이미지가 한 장씩이므로 조건별 장수도 유지된다. 주 규칙은 oracle_matched와 oracle_budget(DP), 순열 10000회, 시드 [20261208, 41], 단측 p = (1 + #{귀무 이득 ≤ 관측 이득}) / (1 + 순열 수), 동점 허용오차 1e-9.
- 평가 (i): 섞은 라벨이 국소 조명인 이미지의 FPR(기존 검정과 같은 방식, **주 결과**).
- 평가 (ii): 섞은 라벨로 정한 임계값을 쓰되 **진짜** 국소 조명 이미지의 FPR (보조).
- 비교를 위해 기존 방식(범주와 라벨 안에서 이미지 단위로 섞기)도 같은 횟수로 다시 계산한다. 규칙 두 개에 대한 Bonferroni 보정 p도 적는다.

**5. 새 오탐만.** 같은 scene의 regular 점수 < 임계값 ≤ 국소 조명 점수인 정상 이미지(scene × shift)만 고른다. 비교용으로 regular와 국소 조명 모두 오탐인 이미지도 같은 방법으로 계산한다. 세 구역(N = 16), 무작위 기대값, 거리는 Figure 1 보강의 정의와 코드를 그대로 쓴다. 이미지 수가 적으므로 이미지를 모두 합친 값도 함께 적는다.

**6. vial 포함·기타.** 판정 표를 같은 기준으로 8개 범주 macro로 다시 만든다(참고용, 판정은 바꾸지 않는다). vial 결정 시점은 커밋과 파일 날짜로 정리한다. 증강 세부는 코드와 저장된 설정에서 옮기고, 실제로 적용된 세기 분포는 증강 난수(시드 0)를 이미지 없이 다시 돌려 계산한다.

### 리뷰 대응 결과 ([results/review_response.md](results/review_response.md))

모두 탐색 분석(리뷰 대응)이며 판정은 바뀌지 않는다. 7개 범주 macro, 괄호는 95% CI.

- **recall:** 공통 R95 임계값에서 실제 recall은 regular 88.6%, 국소 조명 98.7%다. 기존 CI는 처음부터 매 반복 임계값을 재적합한 것이었고, 국소 − 전역 노출 ΔFPR@R95는 +9.7 [+1.2, +23.0]%p다. recall 0.80~0.99의 모든 지점에서 국소 조명의 FPR이 높다.
- **집계 방식:** 최댓값을 상위 0.1%, 1% 픽셀 평균으로 바꿔도 국소 − regular ΔFPR@R95는 +19.0 [+11.4, +34.6], +27.1 [+14.1, +39.4]%p다. 상위 0.1%에서는 ΔAUROC도 −6.1 [−11.6, −0.5]%p로 떨어지므로, 위의 "AUROC는 유지"는 최댓값 점수에서 하락을 확인하지 못했다는 뜻으로 읽어야 한다.
- **배포형 임계값:** `threshold.txt`를 쓰면 FPR이 regular 7.5%에서 국소 조명 39.8%로 는다. vial은 모든 조명에서 100%다. scene 분리 보정에서는 +12.4 [+4.8, +25.0]%p다.
- **오라클 순열:** scene 안에서 섞어도 두 주 규칙의 초과 이득은 유의하지 않다(p = 0.245, 0.212). 보조 평가의 보정 p가 경계(0.067, 0.026)라서 "이득이 없다"가 아니라 "이득을 확인하지 못했다"로 쓴다.
- **새 오탐:** 31장(15 scene). 최댓값이 regular와 같은 곳(16 px 이내)인 것은 1장뿐이다. 스포트라이트 영역이 있는 이미지는 15장뿐이라 영역에 몰리는지는 결론을 낼 수 없다.
- **vial:** 8개 범주에서도 네 방법의 판정은 같다. vial 제외는 vial 기준선 오탐을 본 뒤에 정해졌다(보고서 6.2절).

계산 뒤에 추가한 것은 오라클 순열의 보정 확인 하나다.

```bash
python -m eval.topk_scores              # 저장된 맵 필요 → results/topk_image_scores.csv
python scripts/make_review_response.py  # 저장된 csv만 필요 → results/review_response.md, review_response_recall_curve.png
```

## 시연 (`scripts/demo.py`)

같은 scene의 정상 이미지를 regular와 국소 조명으로 비교한다. 원본, anomaly map, 이미지 점수, 범주별 고정 임계값(FPR@R95)을 보여 준다.

발표용 스크립트 (conda 환경 MVTecAD2 활성화, GPU 확인, 실행 후 eog로 그림 열기):

```bash
scripts/run_demo.sh         # 라이브: GPU 1에서 추론, 약 33초, 진행 상황과 사진별 점수를 바로 출력
scripts/run_demo_saved.sh   # 대체: 저장된 맵으로 같은 그림, 약 2초
```

직접 실행할 때:

```bash
# 모델을 바로 실행 (GPU, DINOv3 가중치, superadd/models/의 메모리 뱅크 필요; RTX 4090에서 약 33초)
# --out을 빼면 저장소의 demo/figures/를 덮어쓴다
CUDA_VISIBLE_DEVICES=1 python scripts/demo.py --live --out /tmp/demo
# 저장된 맵 사용 (모델 없이 몇 초; extract_superadd.py로 뽑은 맵의 위치를 --maps로 지정)
python scripts/demo.py --maps ../analysis_lighting/maps/superadd --out /tmp/demo
# 백업 영상까지 생성 (ffmpeg, 한글 글꼴 fonts-noto-cjk 필요)
python scripts/demo.py --maps ../analysis_lighting/maps/superadd --video
# 다른 쌍: 범주:scene:조명
CUDA_VISIBLE_DEVICES=1 python scripts/demo.py --live --out /tmp/demo --pairs wallplugs:3:shift_2
```

| 쌍 (정상 이미지) | 고정 임계값 | regular 점수 | 국소 조명 점수 |
|---|---:|---:|---:|
| wallplugs 001, regular / shift_2 | 0.825 | 0.790 (정상 판정) | 1.126 (오탐) |
| walnuts 001, regular / shift_1 | 0.822 | 0.797 (정상 판정) | 1.066 (오탐) |
| walnuts 009, regular / shift_1 | 0.822 | 0.788 (정상 판정) | 1.007 (오탐) |

- 그림: [`demo/figures/`](demo/figures/), 백업 영상(2분 17초, 자막 포함, 음성 없음): [`demo/backup_video.mp4`](demo/backup_video.mp4)
- **설명용으로 고른 사례다.** 두 범주 모두 regular 정상 이미지의 70%도 같은 임계값에서 오탐이다. 결론은 7개 범주 macro 수치로 낸다.
- `demo/`의 제품 이미지는 [MVTec AD 2](https://www.mvtec.com/company/research/datasets/mvtec-ad-2) (MVTec Software GmbH, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))를 축소하고 맵과 글자를 더한 것이며, 같은 라이선스를 따른다.

## 평가 규칙

- **`test_public`은 보고용으로만 사용하고, 튜닝(임계값, 하이퍼파라미터, 방법 선택)에는 쓰지 않는다.**
- 오탐지를 줄이는 방법의 설계와 튜닝은 `train`과 `validation`(정상 이미지만 있음) 분할 안에서 한다.
- 고정 검출률 오탐지율에서 임계값은 평가 지표를 정의하는 절차의 일부다(결함 이미지 점수로 recall을 맞추고 같은 임계값을 정상 이미지에 적용). 모델 튜닝에는 쓰지 않는다.
- `test_private` / `test_private_mixed`는 정답이 공개되지 않아 사용하지 않는다.
