# Predicting Employee Attrition (Kaggle Playground S6E12)

- 대회: https://www.kaggle.com/competitions/playground-series-s6e12
- 과제: 직원 퇴사(Attrition) 여부 예측 (이진 분류)
- 평가지표: ROC AUC
- 마감: 2026-12-31 (종료)
- **최종: Private 0.83891, 168위 / 3,513팀 (상위 약 5%)**, 제출 `stack v2`. Public은 0.83888, 869위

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
모든 모델이 `common.run_cv`로 같은 5-fold(StratifiedKFold, seed 42)를 쓰므로 OOF끼리 바로 비교/블렌딩 가능.
```
[s6e12-lgb]  CPU  src/train_lgb.py ─┐ oof_<m>.csv, test_<m>.csv
[s6e12-xgb]  GPU  src/train_xgb.py ─┤
[s6e12-cat]  GPU  src/train_cat.py ─┼─> [s6e12-blend] CPU  src/blend.py
[s6e12-mlp]  GPU  src/train_mlp.py ─┤     순위 평균 (고정 가중치 또는 OOF 탐색) -> submission.csv
[s6e12-glm]  CPU  src/train_glm.py ─┤
[s6e12-gentf-a, -b]  GPU  src/train_gentf.py ─┤
[s6e12-realmlp]  GPU  src/train_realmlp.py ─┘

[s6e12-stack]  CPU  src/stack.py   공개 OOF 데이터셋 3개 + 위 멤버(realmlp 제외) -> nested logistic stack
```
최종 제출용으로 정한 2개: **stack v2**(공개 OOF 사용)와 **v8**(직접 학습한 모델만).

v8 명령:
```powershell
python tools/build_kaggle.py xgb --args "--max_rows 20000" --tag smoke --push   # 빠른 테스트
python tools/build_kaggle.py lgb --push --args "--lr 0.015 --max_depth 2 --num_leaves 4 --min_child_samples 500 --max_bin 1023 --colsample 0.35 --reg_alpha 1 --reg_lambda 30 --cat_smooth 30 --cat_l2 20 --rounds 30000 --early_stop 400 --fe teall+count+nbsum"
python tools/build_kaggle.py xgb --push --args "--lr 0.015 --max_depth 3 --min_child_weight 20 --colsample 0.35 --subsample 0.8 --reg_alpha 1 --reg_lambda 30 --max_bin 1024 --rounds 40000 --te_smooth 100 --fe teall+count+nbsum+digit"
python tools/build_kaggle.py cat --push --args "--lr 0.015 --depth 4 --l2 10 --border_count 1024 --rounds 40000 --early_stop 400 --fe teall+count+nbsum"
python tools/build_kaggle.py mlp --push --args "--rounds 12 --early_stop 12 --dropout 0.5 --n_bins 128 --d_num 32 --seeds 5"
python tools/build_kaggle.py glm --push --args "--sets val+digit --Cs 0.03"
python tools/build_kaggle.py gentf --tag a --push --args "--orders csv rev"
python tools/build_kaggle.py gentf --tag b --push --args "--orders rand0 rand1"
python tools/build_kaggle.py realmlp --push --args "--feat all --seeds 3"
python tools/build_kaggle.py blend --push --args "--models lgb xgb cat mlp glm gentf realmlp --weights glm=0.048 gentf=0.12 realmlp=0.4 --bag gentf=gentf-a,gentf-b"   # 학습 커널이 모두 끝난 뒤
python tools/build_kaggle.py stack --push --args "--variants strict"   # stack v2
kaggle kernels output kimth1106/s6e12-<m> -p C:\kaggle\playground-series-s6e12\outputs\<m>
```
LightGBM/GLM은 GPU 이득이 없어 CPU 커널(GPU 할당량 안 씀). GPU 커널은 동시에 2개까지라 cat은 xgb가 끝난 뒤 올림.
`--args` 값이 `--`로 시작하고 공백이 없으면 `--args=--equal`처럼 `=`로 붙여야 함.
블렌드:
- `--weights glm=0.1`: 지정한 모델은 고정 가중치, 나머지는 남은 몫을 균등 분배 (v6: glm 0.1, 나머지 0.225씩), 순위 평균
- `--bag gentf=gentf-a,gentf-b`: 한 모델의 결과가 여러 커널에 나뉘어 있을 때 log-odds를 평균해 멤버 하나로 묶음 (v7)
- `--equal`: 순위 평균 균등 가중치 (v5)
- 둘 다 없으면 확률 평균 / 순위 평균 각각 simplex 격자(0.05 -> 0.01)로 탐색
- 어느 경우든 4-fold로 가중치를 정하고 나머지 1-fold로 평가하는 held-out 점검을 같이 출력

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
| lgb v6 | lgb v5에서 lr 0.03 -> 0.015, rounds 30000, early stop 400 | 0.83658 ± 0.00060 | 4360초 |
| xgb v6 | xgb v5에서 lr 0.03 -> 0.015, TE smoothing 20 -> 100, + digit | 0.83667 ± 0.00059 | 348초 |
| cat v6 | cat v5에서 lr 0.05 -> 0.015, rounds 40000, early stop 400 | 0.83640 ± 0.00057 | 1257초 |
| mlp v3 | 128 bins, d_num 32, dropout 0.5, 12 epoch, seed 5개 | 0.83612 ± 0.00054 | 564초 |
| glm v1 | val+digit one-hot, C 0.03 | 0.83536 ± 0.00071 | 596초 |
| **blend v6** | 순위 평균, glm 0.1 / 나머지 4개 0.225씩 | **0.83689** | 블렌드 커널 1분 미만 |
| gentf (순서 4개) | GPU, 생성형 transformer, 필드 순서 csv / rev / rand0 / rand1 평균 | 0.83597 | 5698초 + 5730초 |
| **blend v7** | 순위 평균, gentf 0.2 / glm 0.08 / 나머지 4개 0.18씩 | **0.83696** | 블렌드 커널 몇 분 |
| realmlp | GPU, pytabkit RealMLP, 정수부·자릿수 인코딩 125열, 3 epoch, seed 3개 | 0.83686 (단일 모델 최고) | 1449초 |
| **blend v8** | 순위 평균, realmlp 0.4 / gentf 0.12 / glm 0.048 / 나머지 4개 0.108씩 | **0.83713** | 블렌드 커널 몇 분 |
| stack v1 | 공개 OOF + 우리 멤버 384개, nested L2 로지스틱 회귀 | 0.83788 (약간 부풀려진 값, 아래 참고) | |
| **stack v2 (strict)** | 의심 멤버와 10-fold 멤버를 빼고 GPT-2 계열 5개 추가, 370개 | **0.83781** | CPU 약 19분 |

v3 = learning rate 비교 결과로 모델별 lr만 바꾼 버전 (커널 version 3, 출력 `outputs\v3\<m>`).
단일 모델은 올랐지만(lgb +0.0004, xgb +0.0003, cat +0.0001) 세 모델 OOF 상관이 0.995 이상이라 blend는 +0.00003에 그침.
held-out fold 5개 모두 blend > 단일 최고 모델.

v4 = v3 GBM 3개 + mlp v2 (blend 커널 version 4, 출력 `outputs\v4\blend`). blend +0.00021.
held-out fold 5개 모두 blend > 균등 가중 > 단일 최고, fold별 가중치도 xgb 0.19~0.24 / cat 0.36~0.40 / mlp 0.38~0.41로 안정적.
모델이 4개라 simplex 탐색이 길어져 커널 시간이 5분 -> 38분으로 늘어남.

v5 = 얕은 트리 + 값별 TE로 GBM 3개를 다시 학습(커널 version 4, 출력 `outputs\v5\<m>`) + mlp v2, 순위 균등 평균(blend 커널 version 5).
CV는 실험 결과와 같음(아래 "얕은 트리" 절). blend +0.00042, held-out fold 5개 모두 blend > 단일 최고 (+0.00017~0.00026).

v6 = 아래 xgb sweep 결과(lr 0.015)를 GBM 3개 모두에 적용 + xgb digit/TE 100 + mlp v3 + glm (학습 커널 version 5, glm version 1,
blend 커널 version 6, 출력 `outputs\v6\<m>`). 세 GBM 모두 lr만 낮춰 +0.00009~0.00012.
blend는 v5 대비 +0.00012, fold별 +0.00007 / +0.00010 / +0.00010 / +0.00017 / +0.00012 (5/5).

v7 = v6 멤버를 그대로 두고(가중치 x0.8) GenTF 0.2 추가 (blend 커널 version 7, 출력 `outputs\v7\blend`).
v6 대비 +0.00007, fold별 +0.00008 / +0.00005 / +0.00007 / +0.00006 / +0.00009 (5/5). test 순위 상관은 v6와 0.99986.

v8 = 0.6 × v7 + 0.4 × RealMLP (blend 커널 version 8, 출력 `outputs\v8\blend`).
v7 대비 fold별 +0.00016 / +0.00013 / +0.00024 / +0.00016 / +0.00014 (5/5). test 순위 상관은 v7과 0.9996.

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

## 자릿수 키 TE + one-hot GLM (2026-12-14, 커널 `s6e12-xgb-fe` v3, `s6e12-glm-fe` v1)
```powershell
python tools/build_kaggle.py xgb --tag fe --push --args "<xgb v5 인자> --fe teall+count+nbsum+digit"
python tools/build_kaggle.py glm --tag fe --push --args "--sets val val+digit val+digit+pair --Cs 0.03 0.1 0.3"
```
`--fe digit`: 값 종류가 12개 넘는 숫자 열의 정수부 / 소수 첫째 자리 (정수 열은 십의 자리 / 일의 자리, 월급은 백·천 단위와 끝 두 자리) 35개 키를 TE.
GLM (`src/train_glm.py`): 값 one-hot + 표준화한 숫자 열, L2 로지스틱 회귀 (lbfgs).
블렌드 효과는 blend v5 (0.83677) 기준, `(1-a)·v5 + a·새 모델` 순위 섞기, held-out = 4 fold로 a를 정하고 남은 fold에서 평가.

| 실험 | 단일 CV AUC | v5와 상관 | 블렌드 효과 |
|---|---|---|---|
| xgb v5 + digit | 0.83659 (v5 xgb 0.83655, 4/5 fold) | | xgb 교체 시 0.83681 (+0.00004), 5/5 fold |
| GLM val, C 0.03 | 0.83550 | 0.9947 | a 0.10에서 +0.00002, 5/5 |
| GLM val, C 0.1 / 0.3 | 0.83502 / 0.83418 | | |
| GLM val+digit, C 0.03 | 0.83536 | 0.9935 | a 0.15에서 +0.00004 (held-out +0.00003), 5/5 |
| GLM val+digit+pair, C 0.03 / 0.1 / 0.3 | 0.83220 / 0.82528 / 0.81572 | 0.9834 | a 0.05에서 +0.00002 |
| xgb digit 교체 + GLM val+digit (a 0.1) | | | 0.83684 (+0.00007), 5/5 |

- GLM은 C가 작을수록(정규화가 강할수록) 좋아서 0.03이 격자 끝: 더 작은 C는 아직 안 해 봄. 쌍 one-hot은 과적합이 심함.
- 둘 다 방향은 맞지만(모든 fold에서 개선) 크기가 작음: 합쳐서 +0.00007.

## MLP (`src/train_mlp.py`, 커널 `s6e12-mlp`)
숫자형 17개(bool 1개 포함)는 PLE(fold 학습 데이터의 분위수 구간 + 1/n_bins 이상 몰린 값은 별도 좁은 구간) -> feature별 linear+ReLU,
나머지 10개(범주형 6개 + job_level처럼 값이 적은 정수 4개)는 embedding -> MLP [512, 256, 128] (BatchNorm, SiLU, dropout 0.15).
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

### MLP sweep (2026-12-14~15, 커널 `s6e12-mlp-sweep`, wandb `s6e12-mlp-sweep`, `-sweep2`, `-sweep3`)
`--grid ARG=V1,V2 ...`로 데카르트 곱을 한 커널에서 실행 (출력 하위 폴더 `bins128_d32_do0.5` 등). 모두 12 epoch.
```powershell
python tools/build_kaggle.py mlp --tag sweep --push --args "--rounds 12 --early_stop 12 --grid n_bins=64,128 d_num=24,32,48 dropout=0.3,0.4,0.5"
python tools/log_wandb.py --exp mlp-sweep --fe_dir C:\kaggle\playground-series-s6e12\outputs\mlp-sweep --project s6e12-mlp-sweep
```
sweep 1 (seed 1개, CV AUC):

| bins / d_num | do 0.3 | do 0.4 | do 0.5 |
|---|---|---|---|
| 64 / 24 | 0.83537 | 0.83559 | 0.83569 |
| 64 / 32 | 0.83516 | 0.83555 | 0.83566 |
| 64 / 48 | 0.83521 | 0.83545 | 0.83564 |
| 128 / 24 | 0.83561 | 0.83581 | 0.83585 |
| 128 / 32 | 0.83559 | 0.83570 | **0.83592** |
| 128 / 48 | 0.83569 | 0.83584 | 0.83591 |

sweep 2 (128 bins, seed 1개): dropout 0.5가 정점 (d32 0.83592 / 0.6 0.83588 / 0.7 0.83583, d40·d48도 같은 경향).
sweep 3 (128 bins, seed 5개): d32·do0.5 **0.83612**, d48·do0.5 0.83611, d32·do0.6 0.83605, d48·do0.6 0.83605 (mlp v2 0.83586).

- 128 bins(91개 값을 갖는 점수 열이 값마다 구간 하나)가 64 bins보다 약 +0.0003, dropout은 0.5까지 오를수록 좋음
- d_num(임베딩 차원)은 차이 없음: 모델을 키우는 것보다 정규화가 이득 -> mlp v3 = 128 bins, d32, dropout 0.5, seed 5개

## XGBoost one-at-a-time sweep (2026-12-16, 커널 `s6e12-xgb-sweep`, wandb `s6e12-xgb-sweep`)
`--runs`: 기준 설정(base = xgb v5 + digit)에서 인자 하나씩만 바꾼 run을 한 커널에서 실행 (`common.expand_runs`).
```powershell
python tools/build_kaggle.py xgb --tag sweep --push --args "<xgb v5 인자> --fe teall+count+nbsum+digit --runs base te_smooth=5 te_smooth=100 reg_lambda=100 lr=0.015 ..."
python tools/log_wandb.py --exp xgb-sweep --fe_dir C:\kaggle\playground-series-s6e12\outputs\xgb-sweep --ref base --project s6e12-xgb-sweep
```

| 바꾼 인자 (base 값) | CV AUC | base 대비 | 좋아진 fold | blend 교체 효과 |
|---|---|---|---|---|
| base | 0.83659 | | | |
| **lr 0.015** (0.03) | **0.83665** | **+0.00006** | **5/5** | +0.00001 |
| te_smooth 100 (20) | 0.83663 | +0.00005 | 3/5 | +0.00002 |
| colsample 0.2 (0.35) | 0.83663 | +0.00004 | 3/5 | ±0 |
| reg_lambda 100 (30) | 0.83661 | +0.00002 | 5/5 | ±0 |
| subsample 0.6 (0.8) | 0.83660 | +0.00002 | 3/5 | ±0 |
| reg_lambda 10, colsample 0.5, min_child_weight 5/100, te_smooth 10/50 | 0.83658~0.83660 | ±0.00001 | | ±0 |
| max_depth 4 (3) | 0.83657 | −0.00002 | 3/5 | ±0 |
| te_smooth 5 | 0.83654 | −0.00004 | 1/5 | −0.00001 |
| subsample 1.0 | 0.83647 | −0.00011 | 0/5 | −0.00002 |

- 현재 설정이 이미 최적점 근처. 확실한 건 lr을 낮추는 것뿐 -> v6에서 lgb/cat에도 lr 0.015 적용 (둘 다 +0.00009)
- 좋은 설정 3개(lr 0.015, TE 100, colsample 0.2)의 OOF를 평균하면 단독 0.83672지만 blend는 +0.00002

## GenTF: 데이터 생성 방식을 흉내 낸 모델 (`src/train_gentf.py`, 커널 `s6e12-gentf-a`, `-b`)
대회 데이터는 GPT-2 계열 텍스트 생성기(GReaT 방식)가 행을 필드 순서대로 써서 만든 것으로 보임. 근거:
- 원본에 없던 월급 값이 대회 데이터에 새로 나타난 비율이 토큰 분할에 따라 크게 다름: 2+2자리로 나뉘는 값 55%, 1+3자리 값 2.7%
- 정수 경계에서 이직률이 계단처럼 뜀: 번아웃 4.9 -> 5.0에서 0.237 -> 0.333

모델: 행을 `[attrition, 필드1, ..., 필드27]` 토큰열로 보고 작은 causal transformer(238만 파라미터, d_model 128, 4층)가
앞의 필드로 다음 필드를 예측. 점수 = log p(필드 | 이직) − log p(필드 | 잔류), 여기에 사전 log-odds를 더해 확률로 바꿈.
필드 순서마다 네트워크를 따로 학습하고 log-odds를 평균 (공개 노트북에서 고정 순서가 효과가 있다고 보고됨).

| 순서 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | CV AUC |
|---|---|---|---|---|---|---|
| csv | 0.83264 | 0.83338 | 0.83176 | 0.83406 | 0.83266 | |
| rev | 0.83423 | 0.83453 | 0.83327 | 0.83471 | 0.83459 | |
| rand0 | 0.83302 | 0.83309 | 0.83143 | 0.83325 | 0.83215 | |
| rand1 | 0.83444 | 0.83482 | 0.83340 | 0.83530 | 0.83470 | |
| csv + rev | 0.83518 | 0.83572 | 0.83427 | 0.83594 | 0.83524 | 0.83526 |
| rand0 + rand1 | 0.83543 | 0.83549 | 0.83431 | 0.83597 | 0.83526 | 0.83526 |
| **4개 평균** | | | | | | **0.83597** |

v6 blend와 순위 상관 0.9948. `(1-w)·v6 + w·GenTF` 순위 섞기:

| w | CV AUC | v6 대비 | 좋아진 fold |
|---|---|---|---|
| 0.1 | 0.83694 | +0.00005 | 5/5 |
| **0.2** | **0.83696** | **+0.00007** | 5/5 |
| 0.3 | 0.83695 | +0.00006 | 5/5 |
| 0.4 | 0.83691 | +0.00002 | 3/5 |
| 0.5 | 0.83683 | −0.00006 | 0/5 |

w를 4 fold로 고르고 남은 fold로 평가해도 매번 0.2가 뽑히고 평균 +0.00007.
순서를 늘릴 때마다 단일 CV가 크게 오르고(2개 0.83526 -> 4개 0.83597) best epoch가 최대치(15) 근처인 경우가 많아, 순서 추가와 더 긴 학습이 다음 후보.

## RealMLP (2026-12-30, `src/train_realmlp.py`, 커널 `s6e12-realmlp`, fold 0 비교는 `-f0`)
pytabkit의 RealMLP에 숫자를 쪼갠 입력을 넣은 모델. 이 데이터는 정수 경계에서 이직률이 뛰므로 정수부를 범주로 주면 바로 배울 수 있음.
- 모델 설정과 `recipe` 입력은 yekenot의 공개 노트북(`yekenot/ps-s6-e12-realmlp-pytabkit`)을 따름
- `all`에 추가한 키는 dailyline의 글(discussion 773780)과 next2060의 소수 첫째 자리 키를 참고
```powershell
python tools/build_kaggle.py realmlp --tag f0 --push --args "--feat recipe all --only_fold 0"
```

| fold 0 | AUC | mlp v3 대비 |
|---|---|---|
| mlp v3 | 0.83629 | |
| xgb v6 | 0.83667 | +0.00038 |
| RealMLP `recipe`: 정수부 범주, 월급 350구간, WLB 잔차, 값별·정수부 TE (89열) | 0.83687 | +0.00058 |
| RealMLP `all`: recipe + 소수 첫째 자리, 월급 백 단위·끝 3자리, 자릿수 TE (125열) | 0.83689 | +0.00060 |

- 이득은 RealMLP 구조와 recipe 입력에서 나오고, 추가 키의 효과는 +0.00002로 거의 없음 (구조와 입력의 몫은 따로 재지 않음)
- 5-fold (`all`, seed 3개): **0.83686**, fold별 0.83692 / 0.83715 / 0.83604 / 0.83756 / 0.83666

`(1-w)·v7 + w·RealMLP` 순위 섞기 (fold 평균):

| w | 0.1 | 0.2 | 0.3 | **0.4** | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|---|
| v7 대비 | +0.00007 | +0.00012 | +0.00015 | **+0.00017** | +0.00016 | +0.00014 | +0.00011 |

w를 4 fold로 고르고 남은 fold로 평가해도 매번 0.4가 뽑히고 평균 +0.00017 (5/5). mlp v3를 빼고 섞어도 +0.00016으로 비슷해서 그대로 둠.

## 공개 OOF stacking (2026-12-30, `src/stack.py`, 커널 `s6e12-stack`)
같은 5-fold로 만들어진 공개 OOF와 우리 멤버 7개(v7 구성)를 표준화한 logit으로 바꿔 L2 로지스틱 회귀로 합침.
C는 바깥 fold마다 나머지 4 fold 안에서만 고름(nested). public 점수는 어디에도 쓰지 않음.

사용한 공개 데이터:
- [S6E12 OOF Super-Bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) (Dariush Afshar, CC BY 4.0): 멤버 393개, 원작자 29명은 데이터셋의 `members.csv`에 있음
- [S6E12 GPT-2 fixed order OOF](https://www.kaggle.com/datasets/vedant26s/s6e12-gpt2-fixed-order-oof) (vedant26s, CC BY 4.0)
- [S6E12 OOF Judge](https://www.kaggle.com/datasets/next2060/s6e12-oof-judge) (Takehiro Yasuda, Apache 2.0): GPT-2 2개, GenTF 2개

| 조합 | 멤버 수 | nested CV | v7 대비 (fold 평균) | public |
|---|---|---|---|---|
| ours | 7 | 0.83699 | +0.00003 | |
| stack v1: 전부에서 점검에 걸린 16개 제외 | 384 | 0.83788 | +0.00093 | 0.83878 |
| no_atar: amanatar 멤버 27개 제외 | 373 | 0.83778 | +0.00082 | |
| plus_gpt2: no_atar + GPT-2 계열 5개 | 378 | 0.83783 | +0.00087 | |
| **strict (stack v2)**: plus_gpt2에서 10-fold 멤버 8개 제외 | 370 | **0.83781** | +0.00085 (5/5) | **0.83888** |

- amanatar 멤버는 CV만 올리고 public은 내린다는 보고가 참가자 두 명에게서 있었고, v1의 제작자별 점검에서도 혼자 튐(빼면 −0.00012) -> 제외
- 10-fold로 학습한 멤버는 5-fold stack의 CV를 부풀리므로 제외. 제출할 조합(strict)은 결과를 보기 전에 정함
- 제외 후 CV는 −0.00007, public은 +0.00010: 이전 CV가 조금 부풀려져 있었다는 추측과 맞지만 차이가 작아 확정은 아님
- v2에서는 제작자 한 명을 빼도 가장 큰 변화가 −0.00004. v7과 섞는 것은 도움이 안 됨 (stack 비중 1.0이 최고)
- v2 멤버에는 이후에 만든 우리 RealMLP가 들어 있지 않음 (공개 RealMLP는 약 30개 포함)

### GPT-2 비중 추가 실험 (커널 `s6e12-stack-mix`, `src/stack.py --mix`): 채택 안 함
dennis6886의 공개 노트북(`dennis6886/s6e12-attrition-oof-ensemble-lab`, CV 0.83796)이 stacking 위에 GPT-2를 더 섞는 것을 보고 시험.
비중은 4 fold로 고르고 남은 fold로 평가. 결과를 보기 전에 "5개 fold 모두 상승"을 채택 기준으로 정함.
```powershell
python tools/build_kaggle.py mix --push --args=--mix
```

| stack v2에 더한 것 | held-out 평균 | fold별 | 판단 |
|---|---|---|---|
| GPT-2 2개 (비중 0.08~0.12) | +0.000006 | +0.000004 / +0.000010 / +0.000017 / −0.000015 / +0.000013 | 4/5라서 탈락 |
| 우리 RealMLP | 0 | 매번 비중 0이 뽑힘 (0.04만 섞어도 −0.000004) | 효과 없음 |

### CV와 public의 차이 (2026-12-30)
public은 test의 약 20%(약 6만 행)로 계산됨. OOF에서 6만 행을 300번 무작위로 뽑아 우연히 흔들리는 폭을 잼.
- train과 test의 열별 분포: 27개 모두 차이가 우연 범위 안 (누적분포 최대 차이 0.0027, 5% 기준 0.0030)
- 점수 자체의 표준편차는 0.0019라서 public이 CV보다 +0.001~0.0015 높은 것은 우연으로 설명됨
- 두 제출의 점수 차이는 훨씬 안정적:

| 비교 | OOF 표본에서 예상한 차이 | 실제 public 차이 |
|---|---|---|
| v8 − v7 | +0.00017 ± 0.00008 | +0.00016 |
| stack v2 − v7 | +0.00084 ± 0.00018 | +0.00038 |

-> v8의 이득은 예상대로지만 stack v2의 이득은 예상보다 작음. 공개 OOF의 CV가 아직 부풀려져 있을 수 있어 v8을 함께 최종 제출 후보로 둠.

마감 후 확인: private에서 stack v2 − v8 = +0.00061로 OOF 표본의 예상(+0.00067)과 거의 같음. 의심은 빗나갔고 CV가 맞았음.

## 남은 신호 분석 (2026-12-14~16, 로컬, 학습 없음)
모델이 놓친 부분이 있는지 v5/v6 blend의 OOF로 확인. held-out = 4 fold로 보정값을 맞추고 남은 fold에서 AUC 변화.

| 확인한 것 | 결과 |
|---|---|
| 잔차 TE (y − p를 값별로 모음): 열 27개 | chi² 비율 평균 0.58 (1 = 잡음), held-out 모두 ≤ 0 |
| 잔차 TE: 값 2개 조합 351개 | chi² 평균 0.90 (최대 1.21), held-out 모두 < 0 |
| 잔차 TE: 값 3개 조합 120개 (상위 10개 feature) | chi² 평균 1.009, held-out 모두 < 0 (최대 −0.00023) |
| 잔차 TE: 자릿수 키 35개 | chi² 최대 4.12 (manager_support 소수 자리), held-out ≤ +0.00001 |
| 완전히 같은 행 (train 안, train-test, 원본과) | 0개 |
| 가장 가까운 원본 행의 정답 (kNN 1/5/10) | 원본 행은 무작위 train 5,000행보다 오히려 멀다 (거리 3.81 vs 3.60), held-out −0.000003~0 |
| 원본 생성 수식 잔차 (번아웃, WLB; 대회 데이터로 OLS 재적합) | 잔차와 y − p 상관 ±0.0008, held-out −0.000027~+0.000005 |
| id / 행 순서 누수 | AUC(id) 0.4994, 이웃 행 정답 상관 없음 |

-> 2단계 잔차 모델, 조합 TE, 원본 데이터 활용은 모두 효과 없음. 당시에는 데이터의 잡음이 천장이라고 결론 냄.

**정정 (2027-01-02): 이 결론은 틀렸음.** 3등은 월급별 잔차와 원본 데이터로 학습한 생성기 복제에서 신호를 찾아냄 (아래 "최종 결과" 참고).

### 대회 Discussion / 공개 Code에서 본 것 (2026-12-16)
- public 0.839대(100위권)는 대부분 공개 OOF 265~395개의 nested logistic stack(CV 약 0.8378)과
  공개 제출 파일들의 순위/logit 차이를 섞는 노트북의 복사본. 생성형 transformer(GenTF, Field-LLR, HALNet)가 새 다양성의 출처.
- 1위 URAD 0.84164 (12-16, 제출 10회)는 2위(0.83958)보다 +0.00206, 2~25위 폭(0.00051)의 4배. 방법은 공개되지 않음.
- 안 해 본 아이디어: GLM의 out-of-fold logit을 xgb `base_margin`으로 쓰기 (보고: +0.00019, 15/15 fold·seed).

### public 점수 급등의 원인 (2026-12-25 확인)
12-20까지 0.8395 근처이던 공개 노트북이 12-23~24에 0.8447~0.8450으로 뜀. 더 좋은 모델이 아니라 **public 점수로 public 정답을 역추정**한 결과.
- 방법: `omralinovtllama/s6e12-narwhal-public-super-blend`. 공개된 제출 파일 약 900개와 각각의 public 점수로 행별 이탈 확률을 갱신.
  사용한 파일 수에 따라 public 47개 0.83949 -> 292개 0.84048 -> 896개 0.84470. 확인한 0.84496~0.84498 노트북 6개가 모두 여기서 파생.
- `vedant26s/s6e12-0-84-lb-trick-public-up-private-down`: train 데이터로 재현하면 public +0.0040, private −0.0026 (10회 모두 같은 방향).
  NARWHAL 작성자도 private 약 −0.002~−0.006이라고 경고.
- private에서 손해일 가능성이 높아 쓰지 않음. 정직한 방법의 최고치는 공개 OOF stacking CV 약 0.8378~0.8379.
- 상위 팀(0.8451 이상)은 방법을 공개하지 않아 같은 방식인지는 추정.

## 최종 결과와 배운 점 (2027-01-02)
Private 0.83891, **168위 / 3,513팀** (public 869위). 1위 0.83952 (Ian Tomb), 3위 0.83926.
- public 순위는 믿을 수 없었음: public 1위 점수는 0.8481이었지만 private 1위는 0.83952. public 점수로 정답을 역추정하는 방법을 쓰지 않은 것이 맞았음
- 우리 제출 9개는 CV 순서와 private 순서가 거의 같음 (예외는 stack v1과 v2뿐)
- 의심 멤버를 뺀 stack v2가 v1보다 CV는 −0.00007이지만 private은 +0.00008

상위권의 차이는 모델 수가 아니라 **데이터 생성 방식의 활용**이었음.
[3등 풀이](https://www.kaggle.com/competitions/playground-series-s6e12/writeups/3rd-place-solution-employee-attrition-ai-generated) (merkan7, Altan Sener) 요약:
- **생성기 복제**: 원본 5,000행만으로 distilgpt2를 28개 학습. 점수 = log P(행 | 이탈) − log P(행 | 잔류). 최종 모델에서 빼면 CV −0.00024
- **월급별 보정**: 정확히 같은 월급인 사람들의 잔차를 모으되, 생성기가 드물게 고르는 월급만 쓰고 그 월급에 어울리지 않는 사람에게 큰 가중치를 줌. 빼면 CV −0.00030
- 일반 신경망은 전부 빼도 +0.00001로 영향 없음

[6등의 노트북](https://www.kaggle.com/code/michaeljan/s6e12-how-i-found-the-generator) (Michael Jan)도 같은 생성기 복제가 핵심.

우리가 놓친 것:
- GenTF는 같은 발상이었지만 원본이 아니라 대회 데이터로 학습함
- 월급별 잔차 TE도 확인했지만 모든 행을 똑같이 평균해서 신호가 묻힘
- 다음 대회: 합성 데이터라면 생성기 종류와 원본 데이터로 만든 복제 모델부터 확인

## 제출 기록
| 날짜 | 제출 | CV AUC | Public LB | Private LB | 순위 (당시) |
|---|---|---|---|---|---|
| 2026-12-01 | blend v1 | 0.83611 | 0.83726 | 0.83725 | 37 / 73 (1위 0.83843) |
| 2026-12-04 | blend v3 (lgb/xgb lr 0.01, cat lr 0.02) | 0.83614 | 0.83731 | 0.83728 | 332 / 573, 동점 4팀 (1위 0.83945) |
| 2026-12-08 | blend v4 (v3 GBM + mlp v2, xgb 0.22 / cat 0.38 / mlp 0.40) | 0.83635 | 0.83748 | 0.83747 | 550 / 1079, 동점 5팀 (1위 0.83945, 상위 10% 0.8389) |
| 2026-12-12 | blend v5 (얕은 lgb/xgb/cat + teall+count+nbsum, mlp v2, 순위 균등 평균) | 0.83677 | 0.83820 | 0.83795 | 586 / 1543, 동점 9팀 (1위 0.83945, 상위 10% 0.83896) |
| 2026-12-16 | blend v6 (GBM lr 0.015, xgb digit+TE 100, mlp v3, glm 0.1) | 0.83689 | 0.83840 | 0.83805 | 677 / 1921, 동점 7팀 (1위 0.84164, 상위 10% 0.83899) |
| 2026-12-28 | blend v7 (v6 멤버 x0.8 + GenTF 순서 4개 0.2) | 0.83696 | 0.83850 | 0.83815 | 1160 / 3131, 동점 8팀 (1위 0.84755, 상위 10% 0.83922) |
| 2026-12-30 | stack v1 (공개 OOF + 우리 멤버 384개) | 0.83788 | 0.83878 | 0.83883 | 1005 / 3315, 동점 15팀 (1위 0.8481, 상위 10% 0.83937) |
| 2026-12-30 | **stack v2 (strict, 370개)** | 0.83781 | **0.83888** | **0.83891** | 787 / 3324, 동점 30팀 (1위 0.8481, 상위 10% 0.83949) |
| 2026-12-30 | **blend v8 (v7 x0.6 + RealMLP 0.4)** | 0.83713 | 0.83866 | 0.83830 | (최고점은 stack v2) |

## 제출
```powershell
kaggle competitions submit -c playground-series-s6e12 -f submission.csv -m "..."
```
