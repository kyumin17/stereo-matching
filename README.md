# Stereo view synthesis

Stereo 이미지 한 쌍을 삼각형 메시로 매칭하고, 3D로 올린 뒤 다른 시점(두 카메라 사이, 또는 헤드셋의 눈 위치)에서 본 이미지를 합성해 정답과 비교합니다.

## 설치

```bash
pip install -r requirements.txt
```

C++ 컴파일러(`g++` 또는 `clang++`, Windows는 MinGW-w64)도 필요합니다. `canny_mesh.cpp`, `mesh_search.cpp`, `region_stereo.cpp`는 처음 실행할 때 자동으로 컴파일됩니다. 컴파일러가 PATH에 없으면 환경 변수 `CXX`에 경로를 지정하세요.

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
python eval_views.py --scene data/middlebury/scenes2005/HalfSize/Art --out results/art --fill near

# NeuralPassthrough 영상 하나 (기본은 첫 프레임)
python eval_views.py --scene data/neural_passthrough/synthetic/dancestudio/seed000 --out results/npt --fill near

# 폴더 아래 전체
python eval_views.py --root data/neural_passthrough --out results/npt_all --fill near
```

매칭부터 합성, 평가까지 한 번에 실행됩니다. 매칭은 CPU에서, 렌더링은 OpenGL 3.3을 지원하는 GPU(내장 GPU 포함)에서 합니다.

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--fill` | `none` | 남은 구멍 처리. `near`: 시점에 가까운 이미지로 채움, `right`: 우측 이미지로 채움, `none`: 검은색 |
| `--views` | `2 3 4` | [Middlebury] 합성할 시점 |
| `--frames` | `0` | [NeuralPassthrough] 사용할 프레임 (0~29) |
| `--move` | `region` | disparity를 구하는 단위. `region`: 삼각형 묶음(영역), 깊이가 다르면 메시를 찢음. `point`: 꼭짓점, 주변 삼각형이 함께 늘어나고 깊이 차이가 큰 윤곽에서만 메시를 찢음. `split`: `point`와 같지만 매칭 전에 윤곽 위의 꼭짓점을 면마다 나누고, 각자 자기와 연결된 쪽의 픽셀만 비교함 (차이가 `--weld` 이하면 다시 붙임) |
| `--window` | `32` | [`--move point`, `split`] 점 주위에서 비교할 정사각형의 한 변(픽셀) |
| `--tear` | `8` | [`--move point`] 윤곽에서 배경이 물체보다 이만큼(disparity 픽셀) 이상 뒤에 있으면 메시를 찢음 (`0`: 찢지 않음) |
| `--link` | `0.1` | [`--move split`] 윤곽 양쪽의 disparity를 같게 유지하려는 세기 (`0`: 서로 독립) |
| `--area` | `300` | 영역 하나의 크기(픽셀). 영역마다 disparity 하나를 구함 |
| `--canny` | `50 150` | Canny 경계 검출 기준값. 낮출수록 경계가 많아짐 |
| `--shrink` | `3` | 매칭할 때 이미지를 이만큼 줄임 (`1`: 원본 크기). 합성하는 색은 항상 원본에서 가져옴 |
| `--no-check` | 꺼짐 | 좌우 결과가 어긋나는 영역을 배경 값으로 고치는 단계를 끔 |
| `--cut` | 2 | 찢어진 곳의 배경 쪽 가장자리를 이 폭(px)만큼 그리지 않고 다른 이미지로 채움 (0 = 끔) |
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
