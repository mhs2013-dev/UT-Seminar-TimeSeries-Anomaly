# SPY/QQQ Regime-wise TSAD Anomaly Score Analysis

SPY와 QQQ 일별 OHLCV 시계열에 대해 3가지 Time Series Anomaly Detection(TSAD) 방식의 anomaly score를 만들고, 그 score가 시장 Regime별로 어떻게 달라지는지 비교하는 프로젝트입니다.

중요한 점은 `Regime`을 예측하는 분류 문제가 아니라는 것입니다. 모델은 `Regime`을 학습 target으로 사용하지 않고, 학습 후 산출된 anomaly score를 `Regime 0/1/2` 기준으로 나누어 해석합니다.

## Project Question

> Prediction, Reconstruction, Density 기반 anomaly score는 Bull / Choppy / Crisis 구간에서 어떻게 달라지는가?

비교 관점은 다음과 같습니다.

- Regime 2(Crisis / Bear Market)에서 score가 가장 크게 상승하는 모델은 무엇인가?
- Regime 1(Choppy / Correction)은 Regime 0과 Regime 2 사이의 중간적 score를 보이는가?
- SPY와 QQQ에서 모델별 반응 순위가 일관적인가?
- QQQ가 SPY보다 Regime 변화에 더 민감하게 반응하는가?

## Data

`data/` 폴더의 파일을 사용합니다.

| File | Description |
|---|---|
| `SPY.csv` | S&P 500 ETF의 일별 OHLCV + Regime |
| `QQQ.csv` | Nasdaq-100 ETF의 일별 OHLCV + Regime |
| `regime_periods.csv` | Regime 연속 구간 요약 |

원본 컬럼은 `Date`, `Open`, `High`, `Low`, `Close`, `Volume`, `Regime`입니다.

## Feature Engineering

가격 level 자체는 장기 추세의 영향을 크게 받으므로, 모델 입력에는 다음 변환 feature를 사용합니다.

| Feature | Meaning |
|---|---|
| `log_return` | 종가 기준 로그 수익률 |
| `high_low_range` | 당일 고가-저가 변동폭 / 종가 |
| `open_close_return` | 시가 대비 종가 변화율 |
| `volume_change` | 거래량 로그 변화율 |
| `rolling_volatility` | 최근 20일 로그 수익률 표준편차 |

`Regime`은 입력 feature에 포함하지 않습니다.

## Models

| Method | Module | Model | Score |
|---|---|---|---|
| Prediction-based | `models/prediction/` | Ridge linear forecasting | next-step prediction MSE |
| Reconstruction-based | `models/reconstruction/` | MLP AutoEncoder | window reconstruction MSE |
| Density-based | `models/density/` | PCA + Gaussian Mixture | negative log likelihood |

각 모듈 폴더에는 모델 구조와 하이퍼파라미터 설명 README가 별도로 있습니다.

## Train / Validation / Test Split

시계열 데이터이므로 random split을 사용하지 않습니다.

| Split | Date Range |
|---|---|
| Train | `Date <= 2015-12-31` |
| Validation | `2016-01-01 <= Date <= 2019-12-31` |
| Test | `Date >= 2020-01-01` |

Scaler는 train 구간에만 fit하고, validation/test에는 train scaler를 그대로 적용합니다.

## Run

```bash
python main.py
```

빠른 smoke test가 필요하면 AutoEncoder 학습을 건너뛸 수 있습니다.

```bash
python main.py --skip-reconstruction
```

window 길이를 바꾸려면 다음처럼 실행합니다.

```bash
python main.py --lookback 60
```

기본값은 `lookback=20`입니다.

## Output

| Path | Description |
|---|---|
| `models/prediction/*.joblib` | Ridge forecasting 학습 산출물 |
| `models/reconstruction/*.joblib` | MLP AutoEncoder 학습 산출물 |
| `models/density/*.joblib` | PCA + GMM 학습 산출물 |
| `models/*/*_scores.csv` | 모델별 SPY/QQQ score |
| `results/all_model_scores.csv` | 모든 모델 score 통합 파일 |
| `results/regime_score_summary.csv` | Asset/Model/Split/Regime별 통계 |
| `results/regime_score_deltas.csv` | Test 구간 Regime 1/2와 Regime 0의 평균 score 차이 |
| `results/figures/*.png` | boxplot, bar chart, time-series plot |
| `notebooks/analysis_report.ipynb` | 공유용 결과 해석 노트북 |
| `reports/presentation_notes.md` | PPT/보고서 작성용 핵심 해석 메모 |

## Score Normalization

모델마다 raw score scale이 다르므로 train score 기준 z-score 정규화를 적용합니다.

```text
score_z = (score - train_score_mean) / train_score_std
```

따라서 `score_z`는 모델 간, 자산 간 비교에 사용하기 좋습니다. 최종 Regime 비교도 기본적으로 `score_z` 기준입니다.

## Interpretation Guide

`results/regime_score_deltas.csv`에서 다음 값을 봅니다.

- `delta_1_minus_0`: Choppy 구간 평균 score - Bull 구간 평균 score
- `delta_2_minus_0`: Crisis 구간 평균 score - Bull 구간 평균 score

값이 클수록 해당 모델이 안정장 대비 조정장/위기장에서 더 민감하게 반응했다는 의미입니다.

PPT에는 다음 그림을 우선 사용하는 것을 권장합니다.

1. `results/figures/test_mean_score_by_model_regime.png`
2. `results/figures/test_delta_2_minus_0_heatmap.png`
3. `results/figures/asset_delta_comparison.png`
4. `results/figures/SPY_regime_boxplot.png`
5. `results/figures/QQQ_regime_boxplot.png`
6. 대표 `*_timeseries.png` 1~2개

## GitHub Readiness

다른 사람이 저장소를 열었을 때 이해할 수 있도록 다음 문서를 포함했습니다.

- root `README.md`: 전체 프로젝트 개요와 실행법
- `data/README.md`: 데이터 컬럼과 Regime 설명
- `models/*/README.md`: 모델별 원리, 구조, 하이퍼파라미터, 산출물
- `results/README.md`: 결과 CSV/PNG 해석법
- `reports/presentation_notes.md`: PPT 구성과 핵심 결론

## Notes

- 이 프로젝트는 매수/매도 신호 생성이나 수익률 극대화를 목표로 하지 않습니다.
- Regime 조기 예측도 목표가 아닙니다.
- 목적은 동일 데이터에서 TSAD 방법론별 anomaly score의 Regime 민감도를 비교하는 것입니다.
"# UT-Seminar-TimeSeries-Anomaly" 
