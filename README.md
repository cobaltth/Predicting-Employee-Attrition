# Predicting Employee Attrition (Kaggle Playground S6E12)

- 대회: https://www.kaggle.com/competitions/playground-series-s6e12
- 과제: 직원 퇴사(Attrition) 여부 예측 (이진 분류)
- 평가지표: ROC AUC
- 마감: 2026-12-31

## 폴더 구조
코드는 여기(OneDrive), 무거운 파일은 `C:\kaggle\playground-series-s6e12\`(OneDrive 밖).
```
src/          학습/추론 스크립트
notebooks/    EDA
tools/        Kaggle 커널 빌드/푸시 도구
kaggle_job/   Kaggle 커널 폴더

C:\kaggle\playground-series-s6e12\
├── .venv\     Python 3.12 환경
├── data\      train.csv, test.csv, sample_submission.csv
└── outputs\   모델, 제출 파일
```

## 환경
```powershell
cd C:\kaggle\playground-series-s6e12
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r "<이 폴더>\requirements.txt"
C:\kaggle\playground-series-s6e12\.venv\Scripts\Activate.ps1
```

## 데이터
```powershell
python ..\get_data.py playground-series-s6e12   # -> C:\kaggle\playground-series-s6e12\data
```

## 학습 + 앙상블 파이프라인
네 모델 모두 `common.run_cv`로 같은 5-fold(StratifiedKFold, seed 42)를 쓰므로 OOF끼리 바로 비교/블렌딩 가능.
```
[s6e12-lgb]  CPU  src/train_lgb.py ─┐ oof_<m>.csv, test_<m>.csv
[s6e12-xgb]  GPU  src/train_xgb.py ─┤
[s6e12-cat]  GPU  src/train_cat.py ─┼─> [s6e12-blend] CPU  src/blend.py
[s6e12-mlp]  GPU  src/train_mlp.py ─┘     OOF로 가중치 탐색 -> 같은 가중치를 test에 적용 -> submission.csv
```
```powershell
python tools/build_kaggle.py xgb --args "--max_rows 20000" --tag smoke --push   # 빠른 테스트
python tools/build_kaggle.py lgb --push --args "--lr 0.03 --max_depth 2 --num_leaves 4 --min_child_samples 500 --max_bin 1023 --colsample 0.35 --reg_alpha 1 --reg_lambda 30 --cat_smooth 30 --cat_l2 20 --rounds 15000 --fe teall+count+nbsum"
python tools/build_kaggle.py xgb --push --args "--lr 0.03 --max_depth 3 --min_child_weight 20 --colsample 0.35 --subsample 0.8 --reg_alpha 1 --reg_lambda 30 --max_bin 1024 --rounds 20000 --fe teall+count+nbsum"
python tools/build_kaggle.py cat --push --args "--lr 0.05 --depth 4 --l2 10 --border_count 1024 --rounds 20000 --fe teall+count+nbsum"
python tools/build_kaggle.py mlp --args "--rounds 12 --early_stop 12 --dropout 0.3 --n_bins 64 --d_num 24 --seeds 5" --push
python tools/build_kaggle.py blend --push --args=--equal   # 네 학습 커널이 끝난 뒤 (v5: 균등 순위 평균)
kaggle kernels output kimth1106/s6e12-<m> -p C:\kaggle\playground-series-s6e12\outputs\<m>
```
LightGBM은 GPU 이득이 없어 CPU 커널(GPU 할당량 안 씀). GPU 커널은 대기열 때문에 실제 소요 시간이 더 길 수 있음.
블렌드: `--equal`이면 순위 평균 균등 가중치만 계산(v5). 없으면 확률 평균 / 순위 평균 각각 simplex 격자(0.05 -> 0.01)로 탐색, 4-fold로 가중치를 찾고 나머지 1-fold로 평가해 과적합 확인.

| 모델 | 설정 | CV AUC | 학습 시간 |
|---|---|---|---|
| lgb v1 | CPU, lr 0.05, leaves 63, min_child 100 | 0.83513 ± 0.00046 | 200초 |
| xgb v1 | GPU, lr 0.05, depth 6, min_child_weight 5 | 0.83540 ± 0.00042 | 33초 |
| cat v1 | GPU, lr 0.05, depth 6, l2 3 | 0.83590 ± 0.00050 | 312초 |
| **blend v1** | 확률 평균, lgb 0.10 / xgb 0.28 / cat 0.62 | **0.83611** | 블렌드 커널 약 6분 |
| lgb v3 | lr 0.01, rounds 20000 (나머지 v1과 같음) | 0.83555 ± 0.00045 | 1435초 |
| xgb v3 | lr 0.01, rounds 20000 | 0.83570 ± 0.00048 | 109초 |
| cat v3 | lr 0.02, rounds 20000 | 0.83596 ± 0.00052 | 686초 |
| **blend v3** | 확률 평균, lgb 0.05 / xgb 0.34 / cat 0.61 | **0.83614** | 블렌드 커널 약 5분 |
| mlp v2 | GPU, PLE 64 bins, dropout 0.3, 12 epoch, seed 5개 평균 | 0.83597 ± 0.00050 | 498초 |
| **blend v4** | 확률 평균, lgb 0.00 / xgb 0.22 / cat 0.38 / mlp 0.40 | **0.83635** | 블렌드 커널 약 38분 |
| lgb v5 | CPU, lr 0.03, depth 2 / leaves 4, min_child 500, max_bin 1023, colsample 0.35, L1 1 / L2 30, teall+count+nbsum | 0.83649 ± 0.00059 | 2258초 |
| xgb v5 | GPU, lr 0.03, depth 3, min_child_weight 20, colsample 0.35, L1 1 / L2 30, max_bin 1024, teall+count+nbsum | 0.83655 ± 0.00056 | 150초 |
| cat v5 | GPU, lr 0.05, depth 4, l2 10, border_count 1024, teall+count+nbsum | 0.83631 ± 0.00059 | 406초 |
| **blend v5** | 순위 평균 균등 (lgb v5 / xgb v5 / cat v5 / mlp v2 각 0.25) | **0.83677** | 블렌드 커널 1분 미만 |

v3 = learning rate 비교 결과로 모델별 lr만 바꾼 버전 (커널 version 3, 출력 `outputs\v3\<m>`).
단일 모델은 올랐지만(lgb +0.0004, xgb +0.0003, cat +0.0001) 세 모델 OOF 상관이 0.995 이상이라 blend는 +0.00003에 그침.
held-out fold 5개 모두 blend > 단일 최고 모델.

v4 = v3 GBM 3개 + mlp v2 (blend 커널 version 4, 출력 `outputs\v4\blend`). blend +0.00021.
held-out fold 5개 모두 blend > 균등 가중 > 단일 최고, fold별 가중치도 xgb 0.19~0.24 / cat 0.36~0.40 / mlp 0.38~0.41로 안정적.
모델이 4개라 simplex 탐색이 길어져 커널 시간이 5분 -> 38분으로 늘어남.

v5 = 얕은 트리 + 값별 TE로 GBM 3개를 다시 학습(커널 version 4, 출력 `outputs\v5\<m>`) + mlp v2, 순위 균등 평균(blend 커널 version 5).
CV는 실험 결과와 같음(아래 "얕은 트리" 절). blend +0.00042, held-out fold 5개 모두 blend > 단일 최고 (+0.00017~0.00026).

## wandb 학습 곡선 (`tools/log_wandb.py`)
학습 커널은 매 반복의 train/valid logloss·AUC를 `curves_<m>.json`에, 블렌드 커널은 fold별 모델·앙상블 valid 지표를
`blend_results.json`에 저장. Kaggle에는 wandb 키/인터넷이 필요 없고, 로컬에서 다운로드한 출력을 올림.
```powershell
# API 키: C:\kaggle\wandb_api_key.txt 에 한 줄로 저장 (OneDrive/git 밖)
python tools/log_wandb.py --exp v2           # outputs\{lgb,xgb,cat,blend} -> 프로젝트 s6e12-attrition
```
- `<exp>-<model>-f<k>`: 모델 × fold별 run, 반복마다 `train/logloss`, `valid/logloss`, `train/auc`(cat 제외), `valid/auc`
- `<exp>-blend-f<k>`: 앙상블은 반복 축이 없으므로 fold별 valid 값을 같은 축에 수평선으로 표시
- `<exp>-summary`: 모델·앙상블의 fold별/전체 valid logloss·AUC 표와 막대 차트
- 워크스페이스에서 Group으로 묶으면 모델별 선 1개 + fold 편차 띠로 보임

## learning rate 비교 (wandb 프로젝트 `s6e12-lr-sweep`)
fold 0 하나만 학습(`--only_fold 0`)해서 lr마다 run 1개. 조기 종료 200, 최대 20000 반복.
```powershell
python tools/build_kaggle.py xgb --args "--only_fold 0 --lrs 0.01 0.02 0.05 0.1 0.2 --rounds 20000 --out lr-sweep" --tag lr --push
# cat, lgb 도 같은 방식 -> 커널 s6e12-<m>-lr, 출력은 C:\kaggle\<comp>\outputs\lr-sweep\<m>\ 로 다운로드
python tools/log_wandb.py --exp lr-sweep --sweep C:\kaggle\playground-series-s6e12\outputs\lr-sweep
```
- run 이름 `"<model> lr=<lr>"`, group = model. 곡선 패널에서 `valid/auc`, `valid/logloss`를 비교
- `lr-sweep summary` run: lr 대비 best valid AUC / logloss / best_iter / 학습 시간 선 차트(모델별 선 1개)

결과 (2026-12-03, fold 0 valid):

| lr | lgb AUC | xgb AUC | cat AUC | lgb iter / 초 | xgb iter / 초 | cat iter / 초 |
|---|---|---|---|---|---|---|
| 0.01 | **0.83552** | **0.83584** | 0.83615 | 1954 / 203 | 2290 / 24 | 7886 / 321 |
| 0.02 | 0.83544 | 0.83571 | **0.83619** | 955 / 105 | 1283 / 15 | 4030 / 168 |
| 0.05 | 0.83507 | 0.83555 | 0.83587 | 371 / 52 | 466 / 7 | 1527 / 70 |
| 0.1 | 0.83459 | 0.83519 | 0.83596 | 106 / 29 | 181 / 5 | 665 / 36 |
| 0.2 | 0.83415 | 0.83462 | 0.83563 | 47 / 21 | 74 / 4 | 292 / 21 |

- lgb·xgb는 lr을 낮출수록 꾸준히 좋아짐 (0.05 → 0.01: +0.0005, +0.0003). cat은 0.02에서 최고, 0.05~0.2 차이가 작음
- logloss도 같은 순서 (cat 0.02: 0.35060 최저)

## Feature engineering 실험 (wandb 프로젝트 `s6e12-fe`)
`--fe`로 feature 세트를 고르면 세트마다 5-fold 전체를 학습하고 `<out>/<세트>/`에 저장 (`src/common.py`).
- `te`: 고유값 1000개 이하인 feature 26개를 범주로 보고 target encoding (smoothing m=20, `--te_smooth`)
- `combo`: 상위 5개(burnout, engagement, manager_support, salary_hike, years_since_promotion) 쌍 10개의 target encoding
- `count`: train+test에서 각 값의 등장 횟수
- target encoding은 fold 안에서만 계산: 학습 행은 내부 5-fold OOF, valid/test 행은 학습 fold 전체로 계산
```powershell
python tools/build_kaggle.py xgb --args "--lr 0.01 --rounds 20000 --fe base te combo count te+combo te+combo+count" --tag fe --push
python tools/log_wandb.py --exp fe-xgb --fe_dir C:\kaggle\playground-series-s6e12\outputs\fe-xgb
```
결과 (2026-12-05, XGBoost lr 0.01, 나머지 v3와 동일):

| 세트 | feature 수 | CV AUC | base 대비 | base보다 좋은 fold |
|---|---|---|---|---|
| base | 27 | **0.83570** | | |
| count | 54 | 0.83569 | −0.00000 | 2 / 5 |
| te | 53 | 0.83565 | −0.00005 | 2 / 5 |
| te+combo+count | 90 | 0.83535 | −0.00034 | 0 / 5 |
| combo | 37 | 0.83529 | −0.00040 | 0 / 5 |
| te+combo | 63 | 0.83529 | −0.00041 | 0 / 5 |

- te, count는 효과 없음(노이즈 범위), combo는 5개 fold 모두에서 나빠짐 -> 1~3번 아이디어는 XGBoost에 채택하지 않음
- 원본 feature만으로 GBDT가 이미 이 패턴들을 학습하고 있는 것으로 보임 (70만 행, 원래 컬럼 값 종류가 적음)

## 원본 데이터 실험 (2026-12-05, XGBoost lr 0.01)
원본: `uditjain13/employee-attrition-and-hr-analytics-2026` (5,000행, CC0, 대회 Data 탭에 출처로 명시).
학습 커널에 dataset으로 연결되어 있고 `--fe orig / origx5 / flag / origte`로 사용 (원본 행은 학습 fold에만 추가).

| 세트 | CV AUC | base 대비 |
|---|---|---|
| base | 0.83570 | |
| orig | 0.83571 | +0.00001 |
| orig+flag | 0.83568 | −0.00002 |
| origx5+flag | 0.83562 | −0.00008 |
| origte | 0.83566 | −0.00004 |
| orig+flag+origte | 0.83568 | −0.00002 |

모두 노이즈 범위 -> 사용하지 않음. 원본은 feature-이직 관계가 대회 데이터보다 약함 (burnout 8~10 이직률 61.5% vs 71.6%).

## 얕은 트리 + 값별 target encoding (2026-12-09, 커널 `s6e12-lgb-fe`, 출력 `outputs/lgb-shallow/<set>`)
공개 노트북 분석: 원본 데이터의 정답 규칙이 거의 합산(additive) 구조라 깊은 트리는 쓸모없는 상호작용을 배우고,
대회 데이터는 정확한 값마다 고유한 이직률을 가짐 -> 얕은 트리 + 모든 컬럼의 exact-value TE.

LightGBM: lr 0.03, max_depth 2, num_leaves 4, min_child_samples 500, max_bin 1023, feature_fraction 0.35,
L1 1, L2 30, cat_smooth 30, cat_l2 20, 최대 15000 트리 (early stopping 200).
```powershell
python tools/build_kaggle.py lgb --tag fe --push --args "--lr 0.03 --max_depth 2 --num_leaves 4 --min_child_samples 500 --max_bin 1023 --colsample 0.35 --reg_alpha 1 --reg_lambda 30 --cat_smooth 30 --cat_l2 20 --rounds 15000 --fe base teall+count+nbsum"
```
`--fe` 새 항목: `teall` (27개 컬럼 전부 exact-value TE, fold 안에서 out-of-fold), `nbsum` (TE log-odds 합 `te_nb_sum`, 상위 8개 합 `te_top8_sum`).

| 설정 | feature 수 | CV AUC | fold 평균 | 트리 수 (fold별) | blend v4에 섞을 때 |
|---|---|---|---|---|---|
| lgb v3 (leaf 63, lr 0.01) | 27 | 0.83555 | | 1580~1954 | (blend v4에서 weight 0) |
| 얕은 트리, base | 27 | 0.83636 | 0.83637 ± 0.00060 | 4107~6961 | weight 0.5에서 0.83651 (+0.00016), held-out 5/5 |
| **얕은 트리, teall+count+nbsum** | 83 | **0.83649** | 0.83650 ± 0.00059 | 3901~5522 | **weight 0.55에서 0.83673 (+0.00038), held-out 평균 +0.00037, 5/5** |

- 트리 깊이만 바꿔도 +0.0008 (lgb v3 대비 5/5 fold): 단일 모델이 blend v4(0.83635)와 같은 수준.
- 값별 TE는 단독 +0.00013이지만 blend 상관이 0.998 -> 0.996으로 낮아져 blend 기여는 2배 이상.
- CPU 커널에서 두 설정 합쳐 1.5시간 (fold당 7~12분). 트리마다 학습 fold AUC까지 계산하는 것도 시간에 포함됨.

### xgb / cat에도 적용 (2026-12-09, 커널 `s6e12-xgb-fe` v2, `s6e12-cat-fe` v1, 출력 `outputs/{xgb,cat}-shallow/<set>_d<depth>`)
`--depths`로 깊이별 실행. feature는 모두 teall+count+nbsum (83개).
- xgb: lr 0.03, min_child_weight 20, colsample 0.35, subsample 0.8, L1 1, L2 30, max_bin 1024
- cat: lr 0.05, l2 10, border_count 1024 (GPU)

| 모델 | 기존 v3 (깊이 6) | 얕은 트리 + TE | 트리 수 (fold별) | 5-fold 시간 |
|---|---|---|---|---|
| xgb depth 2 | 0.83570 | 0.83648 | 2861~6103 | 216초 |
| **xgb depth 3** | 0.83570 | **0.83655** (단일 모델 최고) | 1782~2705 | 153초 |
| cat depth 3 | 0.83596 | 0.83627 | 2751~3798 | 395초 |
| cat depth 4 | 0.83596 | 0.83630 | 2297~3184 | 399초 |

조합 비교 (held-out = 4 fold로 가중치를 맞추고 나머지 fold로 평가, fold 평균):

| 조합 | 단순 순위 평균 | LR stack (logit 입력) |
|---|---|---|
| blend v4 구성 (xgb v3, cat v3, mlp) | 0.83633 | 0.83634 |
| lgb 얕은 + xgb d3 + cat d4 | 0.83663 | 0.83663 |
| **위 3개 + mlp v2** | **0.83677** (held-out 0.83679) | 0.83677, 가중치 거의 균등 (0.24~0.26) |
| 얕은 5개 + mlp | 0.83674 | 0.83677 |
| 9개 전부 | 0.83672 | 0.83678 |

얕은 GBM 3개 + mlp 단순 평균이 가장 간단하면서 최고 수준 (blend v4 대비 +0.00042). 모델을 더 넣어도 늘지 않음.

## MLP (`src/train_mlp.py`, 커널 `s6e12-mlp`)
숫자형 20개는 PLE(fold 학습 데이터의 분위수 구간 + 1/n_bins 이상 몰린 값은 별도 좁은 구간) -> feature별 linear+ReLU,
범주형 6개 + 값이 적은 정수 4개(job_level 등)는 embedding -> MLP [512, 256, 128] (BatchNorm, SiLU, dropout 0.15).
AdamW + one-cycle (peak lr 2e-3), batch 2048, 최대 30 epoch, valid AUC 기준 조기 종료(patience 5).

| 버전 | CV AUC (OOF 전체) | fold 평균 | GBM blend와 상관 | blend 기여 |
|---|---|---|---|---|
| mlp v1 (seed 1개) | 0.83404 | 0.83466 ± 0.00065 | 0.989 | weight 0.15에서 +0.00005, held-out 5개 중 4개 fold에서 개선 |
| **mlp v2 (seed 5개, 12 epoch, dropout 0.3, 64 bins, d_num 24)** | **0.83586** | 0.83597 ± 0.00050 | 0.995 | weight 0.40에서 0.83634 (+0.00020), held-out 평균 +0.00023, 5/5 fold 개선 |

GPU에서 epoch당 1.4초, 5-fold 2분. v1은 best epoch가 4~8로 일렀음.

### MLP 튜닝 (seed 1개, 커널 `s6e12-mlp` v3, 출력 `outputs/mlp-tune/<preset>`)
`--presets`로 한 커널에서 순서대로 실행. e12 = 최대 12 epoch (one-cycle이 12 epoch에 맞춰 끝남), 조기 종료 없음 수준.

| preset | CV AUC | v3 GBM blend에 섞을 때 |
|---|---|---|
| base (30 epoch, patience 5) | 0.83404 | |
| e12 | 0.83453 | |
| e12 + lr 1e-3 | 0.83414 | |
| **e12 + dropout 0.3** | **0.83518** | weight 0.25에서 +0.00011, 5/5 fold |
| e12 + weight decay 1e-2 | 0.83450 | |
| e12 + batch 4096 | 0.83352 | |
| e12 + 16 bins | 0.83412 | |
| **e12 + 64 bins (d_num 24)** | **0.83496** | weight 0.25에서 +0.00011, 5/5 fold |

두 설정을 합치고 seed 5개를 평균한 것이 mlp v2 (`s6e12-mlp` v4, 출력 `outputs/mlp-v2`).
seed 평균 효과가 커서 단독 CV가 cat(0.83596)과 거의 같아졌고, blend에서 GBM 3개와 비슷한 비중을 받음.

## 제출 기록
| 날짜 | 제출 | CV AUC | Public LB | 순위 (당시) |
|---|---|---|---|---|
| 2026-12-01 | blend v1 | 0.83611 | 0.83726 | 37 / 73 (1위 0.83843) |
| 2026-12-04 | blend v3 (lgb/xgb lr 0.01, cat lr 0.02) | 0.83614 | 0.83731 | 332 / 573, 동점 4팀 (1위 0.83945) |
| 2026-12-08 | blend v4 (v3 GBM + mlp v2, xgb 0.22 / cat 0.38 / mlp 0.40) | 0.83635 | 0.83748 | 550 / 1079, 동점 5팀 (1위 0.83945, 상위 10% 0.8389) |
| 2026-12-12 | blend v5 (얕은 lgb/xgb/cat + teall+count+nbsum, mlp v2, 순위 균등 평균) | 0.83677 | 0.83820 | 586 / 1543, 동점 9팀 (1위 0.83945, 상위 10% 0.83896) |

## 제출
```powershell
kaggle competitions submit -c playground-series-s6e12 -f submission.csv -m "..."
```
