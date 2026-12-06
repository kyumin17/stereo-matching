# Stereo view synthesis

Stereo 이미지 한 쌍을 삼각형 메시로 매칭하고, 3D로 올린 뒤 다른 시점(두 카메라 사이, 또는 헤드셋의 눈 위치)에서 본 이미지를 합성해 정답과 비교합니다.

## 설치

```bash
pip install -r requirements.txt
```

## 데이터 다운로드

```bash
python middlebury.py download             # Middlebury 2005/2006, 약 100MB
python neural_passthrough.py download     # NeuralPassthrough, 약 2GB
```

| 데이터 | 입력 | 정답 시점 |
|---|---|---|
| Middlebury 2005/2006 | view1, view5 | 그 사이의 실제 사진 (view2, 3, 4) |
| NeuralPassthrough (합성) | 헤드셋 카메라 2대 | 카메라보다 9.3cm 뒤의 양쪽 눈 |

## 실행

```bash
# Middlebury 한 장면
python eval_views.py --scene data/middlebury/scenes2005/HalfSize/Art --out results/art --mesh slic --fill near

# NeuralPassthrough 영상 하나 (기본은 첫 프레임)
python eval_views.py --scene data/neural_passthrough/synthetic/dancestudio/seed000 --out results/npt --mesh slic --fill near

# 폴더 아래 전체
python eval_views.py --root data/neural_passthrough --out results/npt_all --mesh slic --fill near
```

매칭부터 합성, 평가까지 한 번에 실행됩니다. GPU(CUDA)가 있으면 자동으로 사용합니다.

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--mesh` | `grid` | `slic`: 슈퍼픽셀 메시 (물체 경계에서 끊어짐), `grid`: 격자 메시 |
| `--fill` | `none` | 남은 구멍 처리. `near`: 시점에 가까운 이미지로 채움, `right`: 우측 이미지로 채움, `none`: 검은색 |
| `--views` | `2 3 4` | [Middlebury] 합성할 시점 |
| `--frames` | `0` | [NeuralPassthrough] 사용할 프레임 (0~29) |
| `--n-segments` | `3000` | [slic] 슈퍼픽셀 개수 |
| `--max-side` | 원본 크기 | 긴 변을 이 크기로 줄여서 실행 (빠른 확인용) |

전체 옵션은 `python eval_views.py --help`로 볼 수 있습니다.

## 결과

`<out>/<장면>/`에 시점(`view3`, `eye000` 등)마다 저장됩니다.

| 파일 | 내용 |
|---|---|
| `view3.png` | 합성 결과 |
| `view3_gt.png` | 정답 |
| `view3_absdiff.png` | 정답과의 차이 (4배 밝게) |
| `view3_source.png` | 픽셀의 출처. 회색: 좌측, 주황: 우측, 파랑: `--fill`, 검정: 없음 |
| `metrics.json` | 장면별 PSNR, SSIM 등 |

전체 표는 `<out>/summary.txt`에 있습니다.
