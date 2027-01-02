# Predicting Employee Attrition (Kaggle Playground S6E12)

직원 이탈 여부를 예측하는 [이진 분류 대회](https://www.kaggle.com/competitions/playground-series-s6e12) (평가지표 ROC AUC, 2026-12-31 종료)

**최종 결과: Private 0.83891, 168위 / 3,513팀 (상위 약 5%)**

## 버전별 점수

| 버전 | 바뀐 점 | CV | Public | Private |
|---|---|---|---|---|
| v1 | LightGBM + XGBoost + CatBoost | 0.83611 | 0.83726 | 0.83725 |
| v3 | learning rate 낮춤 | 0.83614 | 0.83731 | 0.83728 |
| v4 | MLP 추가 | 0.83635 | 0.83748 | 0.83747 |
| v5 | 트리를 얕게 + 값별 target encoding | 0.83677 | 0.83820 | 0.83795 |
| v6 | learning rate 더 낮춤, MLP 튜닝, 선형 모델 추가 | 0.83689 | 0.83840 | 0.83805 |
| v7 | GenTF(생성형 transformer) 추가 | 0.83696 | 0.83850 | 0.83815 |
| v8 | RealMLP 추가 | 0.83713 | 0.83866 | 0.83830 |
| stack v1 | 공개 OOF와 우리 모델 384개를 stacking | 0.83788 | 0.83878 | 0.83883 |
| **stack v2** | 정답이 샌 것으로 의심되는 모델 등을 빼고 GPT-2 추가 (370개) | 0.83781 | **0.83888** | **0.83891** |

v1~v8은 직접 학습한 모델만 사용. CV는 모두 같은 5-fold 기준.

## 배운 점
- **CV를 믿을 것.** CV와 Private의 순서가 거의 같았음. Public 1위 점수는 0.8481이었지만 Private 1위는 0.83952.
- **얕은 트리 + 값별 target encoding**이 직접 학습한 모델 중 가장 큰 개선이었음.
- **비슷한 모델을 튜닝하는 것보다 다른 종류의 모델을 더하는 것**이 효과적이었음 (MLP, GenTF, RealMLP).
- **합성 데이터는 생성 방식부터 볼 것.** [3등](https://www.kaggle.com/competitions/playground-series-s6e12/writeups/3rd-place-solution-employee-attrition-ai-generated)과 [6등](https://www.kaggle.com/code/michaeljan/s6e12-how-i-found-the-generator)은 원본 5,000행으로 데이터 생성기(distilgpt2)를 복제해서 앞섰음. 우리는 이 신호를 놓침.

## 출처
- stacking에 쓴 공개 OOF: [dariushafshar](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) (CC BY 4.0), [vedant26s](https://www.kaggle.com/datasets/vedant26s/s6e12-gpt2-fixed-order-oof) (CC BY 4.0), [next2060](https://www.kaggle.com/datasets/next2060/s6e12-oof-judge) (Apache 2.0)
- RealMLP 설정: [yekenot의 노트북](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit)
