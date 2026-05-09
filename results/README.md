# Results Directory

이 폴더는 `python main.py` 실행 결과를 저장합니다. PPT나 보고서 작성 시 이 폴더의 CSV와 PNG를 바로 사용하면 됩니다.

## Core Tables

| File | Description | Recommended use |
|---|---|---|
| `all_model_scores.csv` | 모든 자산/모델/date별 raw score와 normalized score | 세부 분석, 직접 plot |
| `regime_score_summary.csv` | Asset/Model/Split/Regime별 count, mean, median, std, IQR | 표 기반 결과 요약 |
| `regime_score_deltas.csv` | Test 구간 Regime 1/2 평균 score가 Regime 0보다 얼마나 높은지 | 핵심 결론 표 |

## Figures

| Figure | Meaning | PPT Use |
|---|---|---|
| `SPY_regime_boxplot.png` | SPY Regime별 score 분포 | Regime별 분포 비교 |
| `QQQ_regime_boxplot.png` | QQQ Regime별 score 분포 | Regime별 분포 비교 |
| `test_mean_score_by_model_regime.png` | Test 구간 모델별 평균 score | 모델별 민감도 비교 |
| `test_delta_2_minus_0_heatmap.png` | Regime 2와 Regime 0의 score 차이 heatmap | 위기장 민감도 핵심 그림 |
| `asset_delta_comparison.png` | SPY와 QQQ의 delta 비교 | 자산별 민감도 비교 |
| `*_timeseries.png` | 날짜별 score와 Regime 배경 | 특정 기간 score spike 설명 |

## How to Interpret

- `score_z`는 train score 기준 z-score입니다.
- `delta_2_minus_0`이 클수록 위기장(Regime 2)에 더 민감한 모델입니다.
- `delta_1_minus_0`이 양수이면 조정장(Regime 1)에서도 안정장(Regime 0)보다 anomaly score가 높다는 뜻입니다.
- Boxplot은 분포 이동을, timeseries plot은 score spike와 Regime 구간의 시간적 일치를 보여줍니다.
