# Middlebury 2014 (MiddEval3) 기준 성능 정리

조사일: 2026-12-05. 지표 bad-t = 오차가 t px를 넘는 픽셀 비율(%), 낮을수록 좋음.
우리 데이터: `data/middlebury/MiddEval3/trainingQ` (학습셋 15장면, 1/4 해상도 Q).

## 1. 최근 딥러닝 방법 (논문 보고값, zero-shot)

Middlebury로 fine-tuning하지 않고 학습셋 15장면에서 평가. 시간은 RTX 3090, Q 해상도.
출처: Fast-FoundationStereo Table 1.

| 방법 | Q bad-2 | H bad-2 | 시간 |
|---|---|---|---|
| FoundationStereo (2025) | **1.30** | **1.10** | 496 ms |
| Fast-FoundationStereo | 2.12 | 2.20 | 49 ms (TensorRT 21 ms) |
| MonSter | 3.19 | 4.24 | 336 ms |
| DEFOM-Stereo | 3.50 | 3.76 | 371 ms |
| StereoAnywhere | 3.25 | 4.75 | 427 ms |
| Zero-RAFT-Stereo | 4.42 | 4.68 | 164 ms |
| RT-IGEV (실시간) | 5.59 | 7.82 | 45 ms |
| LightStereo-L (실시간) | 7.70 | 12.55 | 30 ms |

Scene Flow 합성 데이터로만 학습한 모델 (FoundationStereo Table 2, Table 10):

| 방법 | Q bad-2 | H bad-2 | F bad-2 |
|---|---|---|---|
| RAFT-Stereo | – | 12.6 | – |
| IGEV | 6.4 | 8.8 | 13.1 |
| Selective-IGEV | 7.0 | 9.2 | 12.9 |
| IGEV++ | 6.3 | 7.8 | 12.7 |
| NMRF | 5.0 | 10.9 | 35.3 |
| FoundationStereo | 1.3 | 1.1 | 4.8 |

FoundationStereo 해상도별 시간 (RTX 3090): Q 0.55 s, H 2.97 s, F 8.14 s.

## 2. 전통적인 방법 (직접 측정)

`python sgbm_baseline.py` 로 재현 가능. OpenCV BM/SGBM, 튜닝 없는 일반적 파라미터.
지표는 `eval_middlebury.py`와 동일하게 nocc 영역, 장면별 단순 평균.
유효하지 않은 픽셀은 왼쪽의 유효값으로 채운 뒤 평가. 시간은 CPU (Xeon E5-2630 v4).

| 방법 | EPE (px) | bad-1 | bad-2 | 유효 픽셀 | 시간 |
|---|---|---|---|---|---|
| StereoBM | 7.21 | 32.2% | 28.4% | 70.5% | 18 ms |
| SGBM | 4.89 | 26.8% | 22.1% | 82.5% | 132 ms |
| SGBM_3WAY | 4.89 | 25.5% | **21.2%** | 82.7% | 59 ms |
| SGBM_HH | 4.95 | 25.5% | 21.4% | 82.1% | 226 ms |

## 3. 비교 시 주의

- 공식 Middlebury v3 점수는 장면별 가중 평균, 여기 직접 측정값은 단순 평균이라 대략적으로만 비교 가능.
- 우리 데이터는 Q 해상도이므로 1번 표의 Q 열과 비교.
- 논문 시간은 RTX 3090, 이 인스턴스는 RTX 5070. `train.py`는 장면마다 최적화하는 방식이라 1회 추론 네트워크와 시간 성격이 다름.
- 대략적 위치: SGBM ≈ 21%, Scene Flow만 학습한 네트워크 6–13%, 최신 범용 모델 1–5% (bad-2).

## 출처

- [FoundationStereo (arXiv 2501.09898)](https://arxiv.org/html/2501.09898v4)
- [Fast-FoundationStereo (arXiv 2512.11130)](https://arxiv.org/html/2512.11130)
- [Middlebury Stereo Evaluation v3](https://vision.middlebury.edu/stereo/eval3/)
