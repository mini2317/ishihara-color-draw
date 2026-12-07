# 이시하라 그리기

선택한 색각에서 모양이 희미해지도록 색을 학습하는 이시하라식 검사표 생성기입니다. 브라우저에 모양을 그리면 정상·적색약·녹색약 미리보기가 함께 바뀝니다.

**[웹 데모 열기](https://mini2317.github.io/ishihara-color-draw/)**

## 아키텍처와 색 학습 과정

![숫자 마스크와 점 배치부터 색 학습, 브라우저 렌더링과 점수 표시까지 이어지는 7단계 아키텍처](assets/architecture.png)

1. **점 배치와 마스크**. 숫자 0–99의 마스크 위에 원 500개를 배치하고, 각 원의 내부가 숫자에 덮인 비율을 계산합니다.
2. **점 색 샘플링**. 덮인 비율에 따라 글자색과 배경색의 분포 파라미터를 섞고, CIELAB에서 점 색을 뽑습니다.
3. **두 가지 보기**. 한 검사표를 정상 색각과 학습 목표인 적색약 또는 녹색약 색각으로 렌더링합니다.
4. **숫자 판독**. 고정된 ResNet‑18이 정상 보기에서는 숫자를 맞히고 목표 보기에서는 맞히기 어려워지도록 색 파라미터를 갱신합니다.
5. **색 가중치 내보내기**. 적색약용과 녹색약용으로 각각 학습한 색 파라미터 12개를 HTML에 넣습니다.
6. **브라우저에서 그리기**. 입력한 모양에 학습된 색을 적용하고, 세 색각의 미리보기를 JavaScript로 렌더링합니다.
7. **점수 표시**. 0–99로 찍은 숫자에는 색 차이와 공간 배치로 판독 가능성을 추정합니다. 직접 그린 모양과 다른 글자는 색 구분도를 표시합니다.

## 프로젝트의 기여

### 1. 목표 색각에 맞춘 색 최적화

같은 점 배치에 두 판독 목표를 적용합니다. 학습 중 정상 보기의 숫자 인식을 유지하면서, 선택한 색약 보기에서 숫자를 알아보기 어렵게 만드는 색을 찾습니다.

### 2. 파라미터 12개로 줄인 색 생성기

글자와 배경에 CIELAB 평균과 표준편차를 정하는 값 6개씩을 둡니다. 내부 숫자판 실험에서 점마다 색을 내는 신경망(`--model cppn`)과 점 배치까지 학습하는 모델(`--model struct`)을 비교했고, 앱에는 글자와 배경의 색 분포만 학습하는 TwoColor를 사용합니다.

### 3. 자유형 모양의 색각별 비교

숫자판으로 학습한 색을 손으로 그린 모양에도 적용합니다. 브라우저에서 조작한 모양을 세 색각으로 동시에 보고, 자유형 판에는 글자와 바탕의 평균 색 차이를 색 변화 폭과 비교한 구분도를 표시합니다.

### 4. 브라우저에서 실행하는 숫자 판독 추정

색 구분도, 명도 차이, 점 개수, 두 크기의 격자에서 측정한 색·윤곽 상관을 로지스틱 회귀로 학습했습니다. 학습에 사용하지 않은 숫자와 배치 시드로 만든 320개 판의 색각 보기 960개에서 ResNet‑18의 정오답을 예측했습니다.

| 모델 | Brier 점수 ↓ | ROC AUC ↑ |
| --- | ---: | ---: |
| 기존 구분도만 사용 | 0.093 | 0.916 |
| 색과 점 배치를 함께 사용 | **0.029** | **0.995** |

브라우저에는 학습된 계수 7개를 넣습니다. 추정치가 20% 미만이면 `판독 어려움`, 80% 이상이면 `판독 쉬움`, 그 사이는 `애매함`으로 표시합니다. 수치는 분류기 판독에 대한 추정이며 사람 대상으로 보정하지 않았습니다.

## 서비스 화면

![실제 웹 데모에서 점 1,000개로 만든 숫자 42와 정상·적색약·녹색약 미리보기](assets/app-screenshot.png)

*웹 데모에서 숫자 42를 점 1,000개로 만들고, 세 색각별 판독 추정치를 표시한 화면.*

점을 250–2,000개로 바꾸고, 배치 시드와 색 흩어짐을 조정할 수 있습니다. 완성한 판은 1024×1024 PNG로 저장할 수 있습니다. `app/index.html`을 내려받아 브라우저에서 열어도 동작합니다.

## 앱 빌드

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ishihara.web
```

빌드하면 `runs/`에 포함된 색 가중치로 `app/index.html`을 다시 만듭니다.

## 직접 학습하기

```bash
.venv/bin/python -m ishihara.data                                     # 캐시 (macOS Arial Bold 경로 사용)
.venv/bin/python -m ishihara.train clf --seed 0 --out ckpt/clf0.pt     # GPU 권장
.venv/bin/python -m ishihara.train clf --seed 1 --out ckpt/clf_ind.pt
.venv/bin/python -m ishihara.checks                                   # 단위 검사
.venv/bin/python -m ishihara.train gen --name my_protan --cvd protan   # 생성기 학습
.venv/bin/python -m ishihara.train eval --run runs/my_protan          # 4가지 눈으로 채점
.venv/bin/python -m ishihara.gui --run runs/my_protan                 # matplotlib 뷰어
```

숫자 판독 추정 실험은 Node.js와 위 단계에서 생성한 캐시·분류기 체크포인트를 사용합니다. `.venv/bin/python -m experiments.visibility`로 비교 점수를 다시 계산할 수 있습니다. `--write-weights`를 붙이면 브라우저용 계수를 갱신합니다.

## 저장소 구조

```
ishihara/   코드 (data, model, train, checks, gui, web)
app/        그리기 앱 (빌드 결과, GitHub Pages 로 배포)
runs/       앱이 쓰는 학습된 색 두 개
assets/     README에 표시하는 아키텍처 그림과 서비스 화면
experiments/ 숫자 판독 추정 모델의 학습과 평가
```

## 한계

- 초기 사람 평가는 색약 관찰자 1명과 정상 관찰자 1명으로 진행했습니다.
- 청색약은 다루지 않습니다.
- 색약 눈은 시뮬레이션입니다. 진단 도구가 아닙니다.

판을 읽어 본 결과를 [이슈](https://github.com/mini2317/ishihara-color-draw/issues/new?template=plate.yml)로 남겨 주시면 기준을 다듬는 데 씁니다.

## 관련 연구

- Machado, Oliveira, Fernandes (2009). A Physiologically-based Model for Simulation of Color Vision Deficiency. *IEEE TVCG* 15(6).
- Nussbaum, Pedersen, Green, Hagen (2026). Optimizing Pseudo-Isochromatic Plates Based Testing Through Adaptive Spatial and Chromatic Modulation. *Color Research & Application* 51(5). [doi:10.1002/col.70122](https://doi.org/10.1002/col.70122). 색 노이즈, 점 크기, 밝기 차가 정답률을 좌우한다는 결과가 이 프로젝트의 실험과 같은 방향입니다.

## 라이선스

[MIT](LICENSE)
