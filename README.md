__Drone Sound Detection__

ML pipeline for Drone vs Noise binary classification from audio, robust to heavy environmental noise and optimized for low-latency, low-compute inference.

__Pipeline__: Raw audio → Preprocessing → Mel spectrogram → CNN → Prediction (drone / noise)

__Robustness__: Data augmentation (pitch, echo, volume, time stretch) and mel features.
__Efficiency__: CNN on 128×128 mel spectrograms; suitable for on-device deployment.

__Results__
| Epoch | Train Loss | Val Loss | Val Accuracy |
|-------|------------|----------|--------------|
| 1     | 0.4028     | 0.2284   | 91.89%       |
| 5     | 0.1626     | 0.0924   | 96.86%       |
| 25    | 0.0960     | 0.0753   | 97.94%       |

Trained on 19,732 labeled audio samples (4,017 drone / 15,715 noise).

__Dataset__
Yehiel Levi: https://www.kaggle.com/datasets/yehiellevi/dataset-balanced-n-weighted-final?resource=download

__Usage__
`python -m src.train --config config/default.yaml --data_dir data/raw`
