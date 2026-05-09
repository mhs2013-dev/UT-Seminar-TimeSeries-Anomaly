# Source Utilities

이 폴더는 모델에 공통으로 쓰이는 설정, 전처리, 분석 함수를 담고 있습니다.

## Files

| File | Role |
|---|---|
| `config.py` | 프로젝트 경로, 자산 목록, feature 목록, split date, random seed 설정 |
| `data_utils.py` | CSV 로딩, feature engineering, train scaler fitting, sliding window 생성 |
| `analysis.py` | score 통합, Regime별 summary table 생성, PPT용 figure 저장 |

## Key Design Choices

- `Regime`은 feature로 사용하지 않고 metadata로만 보존합니다.
- Scaler는 train 구간에만 fit합니다.
- Prediction model과 reconstruction/density model은 window 정의가 다릅니다.
  - Prediction: 과거 `L`일로 다음 날 feature 예측
  - Reconstruction/Density: 현재 날짜를 포함한 `L`일 window 평가

## Main Output Functions

`analysis.py`는 다음 산출물을 만듭니다.

- `results/all_model_scores.csv`
- `results/regime_score_summary.csv`
- `results/regime_score_deltas.csv`
- `results/figures/*.png`
