# Density-based Model

이 모듈은 window를 PCA로 낮은 차원에 투영한 뒤 Gaussian Mixture Model(GMM)로 분포를 추정하고, 낮은 확률 밀도의 window를 이상하게 봅니다.

## Core Idea

정상적인 시장 window는 train 구간에서 관측된 분포의 고밀도 영역에 위치할 가능성이 높습니다. 반대로 위기장이나 급격한 변동 구간의 window는 train distribution에서 낮은 확률을 받을 수 있습니다.

```text
X window -> PCA latent z -> GMM density p(z)
score = -log p(z)
```

확률 밀도 `p(z)`가 낮을수록 `-log p(z)`가 커지므로 anomaly score가 상승합니다.

## Model Structure

모델은 두 단계 pipeline입니다.

1. `PCA`: flatten window를 저차원 latent vector로 압축
2. `GaussianMixture`: latent vector의 확률 밀도 추정

기본 설정에서는 다음과 같이 동작합니다.

- 입력: `lookback * n_features` 길이의 flatten window
- 기본 feature 수: 5
- 기본 lookback: 20
- 기본 입력 차원: `20 * 5 = 100`
- PCA latent 차원: 최대 10
- GMM component 수: 4

## Hyperparameters

### PCA

| Parameter | Value | Meaning |
|---|---:|---|
| `n_components` | `min(10, input_dim, train_size - 1)` | latent dimension |
| `random_state` | `42` | reproducibility |

### Gaussian Mixture

| Parameter | Value | Meaning |
|---|---:|---|
| `n_components` | `4` | number of Gaussian components |
| `covariance_type` | `full` | each component has full covariance |
| `reg_covar` | `1e-5` | covariance regularization |
| `n_init` | `3` | number of initializations |
| `random_state` | `42` | reproducibility |

## Training

Train split window만 사용합니다.

```text
train window -> PCA fit -> latent z_train -> GMM fit
```

Validation/Test window는 같은 PCA로 변환한 뒤 GMM negative log likelihood를 계산합니다. Regime은 학습에 사용하지 않습니다.

## Saved Files

실행 후 이 폴더에 다음 파일이 저장됩니다.

| File | Description |
|---|---|
| `SPY_pca_gmm.joblib` | SPY PCA + GMM pipeline |
| `QQQ_pca_gmm.joblib` | QQQ PCA + GMM pipeline |
| `SPY_scores.csv` | SPY density anomaly score |
| `QQQ_scores.csv` | QQQ density anomaly score |

## Score Meaning

`score`가 높다는 것은 해당 window가 train 구간의 latent distribution에서 드문 위치에 있다는 뜻입니다. 이 방식은 예측 실패나 복원 실패보다는 "분포에서 얼마나 멀리 떨어져 있는가"를 직접적으로 측정합니다.
