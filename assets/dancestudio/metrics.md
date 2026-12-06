# dancestudio / seed004 / frame 0

| 시점 | PSNR (전체) | SSIM (전체) | PSNR (합성된 영역) | SSIM (합성된 영역) | 합성된 비율 |
|---|---|---|---|---|---|
| 왼쪽 눈 (`eye_left`) | 21.52 | 0.900 | 29.82 | 0.947 | 94.9% |
| 오른쪽 눈 (`eye_right`) | 21.44 | 0.895 | 29.52 | 0.944 | 94.7% |
| 평균 | 21.48 | 0.897 | 29.67 | 0.945 | 94.8% |

- 전체: 검은 영역도 오차로 계산합니다. 검은 영역은 대부분 두 카메라의 시야 밖이라 입력 이미지에 정보가 없는 곳입니다.
- 합성된 영역: 검은 영역을 뺀 픽셀만 계산합니다.

```bash
python eval_views.py --scene data/neural_passthrough/synthetic/dancestudio/seed004 --out results/npt --mesh slic --fill near
```

데이터: [NeuralPassthrough](https://github.com/facebookresearch/NeuralPassthrough) (Xiao et al., SIGGRAPH 2022)
