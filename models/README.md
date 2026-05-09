# Model Modules

이 폴더는 TSAD 방법론별 모델 구현과 학습 산출물을 담습니다.

## Modules

| Folder | Method | Model |
|---|---|---|
| `prediction/` | Prediction-based | Ridge linear forecasting |
| `reconstruction/` | Reconstruction-based | MLP AutoEncoder |
| `density/` | Density estimation-based | PCA + Gaussian Mixture |

각 하위 폴더에는 다음 항목이 있습니다.

- `model.py`: 학습, scoring, 저장 로직
- `README.md`: 모델 원리, 구조, 하이퍼파라미터 설명
- `*.joblib`: 학습된 모델 산출물
- `*_scores.csv`: 자산별 anomaly score

## Common Rule

모든 모델은 `Regime`을 입력이나 target으로 사용하지 않습니다. 모델은 feature window만 보고 anomaly score를 만들고, Regime은 이후 score 비교에만 사용됩니다.
