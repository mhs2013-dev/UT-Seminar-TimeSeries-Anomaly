# Presentation Notes

이 문서는 PPT와 최종 보고서를 빠르게 만들기 위한 핵심 요약입니다.

## 1. Project Goal

본 프로젝트는 SPY와 QQQ 금융 시계열에 대해 prediction-based, reconstruction-based, density-based TSAD 방법을 적용하고, 각 방법이 산출한 anomaly score가 시장 Regime별로 어떻게 달라지는지 비교한다.

중요한 점은 Regime을 예측하는 classification task가 아니라는 것이다. Regime은 모델 학습에 사용하지 않고, score 해석을 위한 사후 분석 label로만 사용한다.

## 2. Methods

| Category | Implemented Model | Anomaly Score |
|---|---|---|
| Prediction | Ridge linear forecasting | next-step prediction MSE |
| Reconstruction | MLP AutoEncoder | window reconstruction MSE |
| Density | PCA + Gaussian Mixture | negative log likelihood |

모든 모델은 동일한 feature set과 동일한 chronological split을 사용한다.

## 3. Data and Features

사용 데이터는 `SPY.csv`, `QQQ.csv`이며 기간은 2001-01-02부터 2026-04-30까지다.

원본 OHLCV에서 다음 feature를 생성했다.

- `log_return`
- `high_low_range`
- `open_close_return`
- `volume_change`
- `rolling_volatility`

가격 level 대신 return/volatility 중심 feature를 사용하여 장기 가격 상승 추세가 anomaly score를 지배하지 않도록 했다.

## 4. Key Result Table

아래 표는 Test 구간에서 Regime 0 대비 Regime 2 평균 normalized score가 얼마나 상승했는지를 보여준다.

| Asset | Model | Regime 0 Mean | Regime 1 Mean | Regime 2 Mean | Delta 2-0 |
|---|---|---:|---:|---:|---:|
| QQQ | density_pca_gmm | -0.528 | 0.527 | 1.291 | 1.819 |
| QQQ | prediction_ridge | -0.206 | 0.110 | 0.608 | 0.814 |
| QQQ | reconstruction_mlp_ae | -0.447 | 0.414 | 1.849 | 2.296 |
| SPY | density_pca_gmm | -0.626 | 0.486 | 1.899 | 2.525 |
| SPY | prediction_ridge | -0.187 | 0.128 | 1.310 | 1.497 |
| SPY | reconstruction_mlp_ae | -0.464 | 0.421 | 4.146 | 4.611 |

## 5. Main Findings

1. 모든 모델에서 Regime 2의 score가 Regime 0보다 높게 나타났다.
2. Reconstruction-based MLP AutoEncoder가 Regime 2에서 가장 큰 score 상승을 보였다.
3. Regime 1은 대체로 Regime 0보다 높고 Regime 2보다 낮아, 조정장 성격이 score에 반영되었다.
4. Prediction model도 Regime 2에서 상승하지만, reconstruction/density 방식보다 상승폭이 작았다.
5. Time-series plot에서 score spike가 Regime 1 또는 Regime 2 배경 구간과 겹치는지 확인할 수 있다.

## 6. Recommended PPT Flow

1. Problem Definition: Regime classification이 아니라 TSAD score 분석임을 명확히 설명
2. Data: SPY/QQQ, Regime 0/1/2, feature engineering 소개
3. Method: Prediction, Reconstruction, Density 세 방식의 score 정의
4. Experimental Setup: train/validation/test split, lookback, score normalization
5. Result 1: `test_mean_score_by_model_regime.png`
6. Result 2: `test_delta_2_minus_0_heatmap.png`
7. Result 3: SPY/QQQ boxplot 비교
8. Result 4: 대표 time-series plot으로 score spike와 Regime 배경 설명
9. Conclusion: Reconstruction이 가장 regime-sensitive했고, 모든 방식이 위기장에 반응함

## 7. Figure Checklist

PPT에 넣기 좋은 그림은 다음 순서가 적절하다.

- `results/figures/test_mean_score_by_model_regime.png`
- `results/figures/test_delta_2_minus_0_heatmap.png`
- `results/figures/asset_delta_comparison.png`
- `results/figures/SPY_regime_boxplot.png`
- `results/figures/QQQ_regime_boxplot.png`
- 대표 time-series figure 1~2개

## 8. Limitations

- Regime label 자체는 rule-based label이므로 절대적인 정답이라기보다 분석 기준이다.
- 모델 하이퍼파라미터는 baseline 비교 목적의 보수적 설정이며, 최적화 탐색은 수행하지 않았다.
- 본 프로젝트는 매수/매도 신호나 수익률 개선을 목표로 하지 않는다.
