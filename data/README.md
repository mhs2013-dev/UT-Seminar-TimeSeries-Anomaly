# Data Directory

이 폴더는 프로젝트 입력 데이터입니다. 모델 학습과 분석은 모두 이 폴더의 CSV 파일을 기준으로 수행됩니다.

## Files

| File | Rows | Description |
|---|---:|---|
| `SPY.csv` | 6,369 | SPY ETF daily OHLCV data with Regime label |
| `QQQ.csv` | 6,369 | QQQ ETF daily OHLCV data with Regime label |
| `regime_periods.csv` | 34 | Consecutive Regime interval summary |

## Columns

`SPY.csv`와 `QQQ.csv`는 동일한 구조입니다.

| Column | Meaning | Used as model input? |
|---|---|---|
| `Date` | Trading date | metadata |
| `Open` | Opening price | feature source |
| `High` | Daily high price | feature source |
| `Low` | Daily low price | feature source |
| `Close` | Closing price | feature source |
| `Volume` | Trading volume | feature source |
| `Regime` | Market regime label | analysis label only |

## Regime Definition

| Regime | Label | Interpretation |
|---:|---|---|
| `0` | Bull / Uptrend | stable upward market |
| `1` | Choppy / Correction | correction or unstable market |
| `2` | Crisis / Bear Market | crisis or bearish market |

`Regime`은 모델 학습 target으로 사용하지 않습니다. 모델이 anomaly score를 만든 뒤, 그 score를 Regime별로 나누어 비교하는 데만 사용합니다.

## Feature Engineering

원본 OHLCV는 `src/data_utils.py`에서 다음 feature로 변환됩니다.

| Feature | Formula / Meaning |
|---|---|
| `log_return` | `log(Close_t / Close_t-1)` |
| `high_low_range` | `(High_t - Low_t) / Close_t` |
| `open_close_return` | `(Close_t - Open_t) / Open_t` |
| `volume_change` | `log(Volume_t / Volume_t-1)` |
| `rolling_volatility` | 20-day rolling standard deviation of `log_return` |

Scaler는 train 구간에만 fit됩니다.
