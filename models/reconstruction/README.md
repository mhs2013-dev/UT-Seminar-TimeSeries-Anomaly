# Reconstruction-based Model

이 모듈은 AutoEncoder가 입력 window 자체를 다시 복원하도록 학습하고, 원본 window와 복원 window의 차이를 anomaly score로 사용합니다.

## Core Idea

AutoEncoder는 train 구간에서 자주 나타나는 window 형태를 압축하고 복원하는 법을 배웁니다. 평소와 다른 패턴의 window가 들어오면 복원이 어려워지고 reconstruction error가 커집니다.

```text
X[t-L+1 : t] -> encoder -> latent -> decoder -> reconstructed X[t-L+1 : t]
score = mean((X - reconstructed X)^2)
```

## Model Structure

사용 모델은 `sklearn.neural_network.MLPRegressor`로 구현한 MLP AutoEncoder입니다.

- 입력: `lookback * n_features` 길이의 flatten window
- 출력: 입력과 같은 차원의 reconstructed window
- 기본 feature 수: 5
- 기본 lookback: 20
- 기본 입력/출력 차원: `20 * 5 = 100`

Hidden layer 구조는 다음과 같습니다.

```text
100 -> 64 -> 16 -> 64 -> 100
```

여기서 `16` 차원 layer가 bottleneck 역할을 합니다. 입력 window를 작은 표현으로 압축한 뒤 다시 복원하게 만들어, 일반적이지 않은 window에서 error가 커지도록 설계했습니다.

## Hyperparameters

| Parameter | Value | Meaning |
|---|---:|---|
| `hidden_layer_sizes` | `(64, 16, 64)` | encoder-bottleneck-decoder structure |
| `activation` | `relu` | nonlinear activation |
| `solver` | `adam` | optimizer |
| `alpha` | `1e-4` | L2 regularization |
| `batch_size` | `128` | mini-batch size |
| `learning_rate_init` | `1e-3` | initial learning rate |
| `max_iter` | `300` | maximum training iterations |
| `early_stopping` | `True` | stop when validation score stops improving |
| `validation_fraction` | `0.15` | internal validation ratio from train windows |
| `n_iter_no_change` | `20` | patience for early stopping |
| `random_state` | `42` | reproducibility |

## Training

Train split의 window만 AutoEncoder 학습에 사용합니다.

```text
Input = train window
Target = same train window
```

Validation/Test 구간은 학습하지 않고 score 계산에만 사용합니다. Regime은 학습 target이 아닙니다.

## Saved Files

실행 후 이 폴더에 다음 파일이 저장됩니다.

| File | Description |
|---|---|
| `SPY_mlp_autoencoder.joblib` | SPY AutoEncoder model |
| `QQQ_mlp_autoencoder.joblib` | QQQ AutoEncoder model |
| `SPY_scores.csv` | SPY reconstruction anomaly score |
| `QQQ_scores.csv` | QQQ reconstruction anomaly score |

## Score Meaning

`score`가 높다는 것은 해당 window의 전체적인 형태가 train 구간에서 학습한 일반적인 패턴과 다르다는 뜻입니다. 단일 날짜의 튐뿐 아니라, 여러 날짜에 걸친 변동성 확대나 구조적 패턴 변화에도 민감할 수 있습니다.
