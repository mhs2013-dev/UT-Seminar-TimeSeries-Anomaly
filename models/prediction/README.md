# Prediction-based Model

이 모듈은 과거 window로 다음 시점 feature를 예측하고, 실제값과 예측값의 차이를 anomaly score로 사용합니다.

## Core Idea

정상적이고 반복적인 시장 패턴에서는 과거 `L`일 feature로 다음 날 feature를 비교적 잘 예측할 수 있습니다. 반대로 급격한 변동, 방향 전환, 위기 구간에서는 예측 오차가 커지므로 anomaly score가 상승합니다.

```text
X[t-L : t-1] -> predicted x[t]
score = mean((x[t] - predicted x[t])^2)
```

## Model Structure

사용 모델은 `sklearn.linear_model.Ridge`입니다.

- 입력: `lookback * n_features` 길이의 flatten window
- 출력: 다음 날짜의 feature vector
- 기본 feature 수: 5
- 기본 lookback: 20
- 기본 입력 차원: `20 * 5 = 100`
- 출력 차원: 5

선형 모델을 사용한 이유는 다음과 같습니다.

- forecasting error 기반 TSAD의 원리를 명확하게 보여줌
- 학습 속도가 빠르고 재현성이 좋음
- 복잡한 딥러닝 모델보다 baseline 비교 모델로 해석이 쉬움

## Hyperparameters

| Parameter | Value | Meaning |
|---|---:|---|
| `alpha` | `1.0` | Ridge L2 regularization strength |
| `random_state` | `42` | reproducibility |

## Training

Train split에 해당하는 window만 사용해 학습합니다.

```text
Train: Date <= 2015-12-31
Validation/Test: scoring only
```

Regime은 학습에 사용하지 않습니다. Regime은 score 계산 후 그룹별 비교에만 사용합니다.

## Saved Files

실행 후 이 폴더에 다음 파일이 저장됩니다.

| File | Description |
|---|---|
| `SPY_ridge_forecaster.joblib` | SPY forecasting model |
| `QQQ_ridge_forecaster.joblib` | QQQ forecasting model |
| `SPY_scores.csv` | SPY prediction anomaly score |
| `QQQ_scores.csv` | QQQ prediction anomaly score |

## Score Meaning

`score`가 높다는 것은 해당 날짜의 feature가 과거 window로부터 예측하기 어려웠다는 뜻입니다. 금융 시계열에서는 급락, 급등, 변동성 확대, 거래량 급변 구간에서 score가 높아질 수 있습니다.
