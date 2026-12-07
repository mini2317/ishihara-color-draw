# 이시하라 검사표 생성기

색약 시뮬레이션과 숫자 분류기로 이시하라식 검사표의 색을 학습합니다. 학습된 색으로, 직접 그린 모양을 바로 검사표로 바꿔 볼 수 있습니다.

**[데모 열기](https://mini2317.github.io/ishihara-color-draw/)** · 설치 없이 브라우저에서 돌아갑니다

## 그리기 앱

판 위에 그리거나 글자를 찍으면 그 모양이 점묘 검사표가 됩니다. 오른쪽에 정상, 적색약, 녹색약 눈으로 본 모습과 **구분도**가 함께 나옵니다. 구분도는 그린 점과 바탕 점이 그 눈에서 얼마나 구분되는지를 나타내는 숫자이고, 숫자 분류기 없이 계산하기 때문에 어떤 모양에도 쓸 수 있습니다.

- 숨길 눈: 적색약 / 녹색약
- 점 개수: 250–2,000개, 기본 500개
- 점 배치 시드: 0–999999의 정수
- 색 흩어짐: 0–2배. 0으로 내리면 색약 눈에서도 모양이 보입니다
- PNG 저장 (1024px)

`app/index.html` 파일 하나로 되어 있어서, 내려받아 더블클릭해도 열립니다.

앱은 숨길 눈의 구분도가 0.4 미만일 때 "숨겨짐", 1.0 이상일 때 "보임"으로 표시합니다.

## 색을 찾는 방법

생성기는 글자색과 배경색의 CIELAB 분포 두 개, 즉 숫자 12개뿐입니다. 점마다 이 분포에서 색을 하나씩 뽑습니다.

```
점이 글자를 덮는 비율 m ──► V = m·V_글자 + (1−m)·V_배경 ──► Lab 평균·표준편차 ──► 점 색 샘플
                                                                         │
                     ┌───────────────────────────────────────────────────┤
                     ▼                                                   ▼
               정상 눈 이미지                              색약 눈 이미지 (Machado 2009)
                     │                                                   │
                 ResNet-18 (동결) ── 맞히게 ──┐       ┌── 못 맞히게 ── ResNet-18 (동결)
                                              ▼       ▼
                                        손실 → 숫자 12개만 갱신
```

학습에는 숫자 0–99와 무작위로 배치한 원 500개를 사용합니다. 학습 해상도는 256×256입니다.

점별 색을 내는 작은 신경망(CPPN, `--model cppn`)과 점 위치·크기까지 학습하는 버전(`--model struct`)도 들어 있습니다. 둘 다 숫자 12개짜리보다 나은 점이 없어서 기본값은 아닙니다.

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

## 저장소 구조

```
ishihara/   코드 (data, model, train, checks, gui, web)
app/        그리기 앱 (빌드 결과, GitHub Pages 로 배포)
runs/       앱이 쓰는 학습된 색 두 개
```

## 한계

- 사람 평가는 색약 관찰자 1명과 정상 관찰자 1명뿐입니다. 구분도 기준도 그 결과로 잡았습니다.
- 청색약은 다루지 않습니다.
- 색약 눈은 시뮬레이션입니다. 진단 도구가 아닙니다.

판을 읽어 본 결과를 [이슈](https://github.com/mini2317/ishihara-color-draw/issues/new?template=plate.yml)로 남겨 주시면 기준을 다듬는 데 씁니다.

## 관련 연구

- Machado, Oliveira, Fernandes (2009). A Physiologically-based Model for Simulation of Color Vision Deficiency. *IEEE TVCG* 15(6).
- Nussbaum, Pedersen, Green, Hagen (2026). Optimizing Pseudo-Isochromatic Plates Based Testing Through Adaptive Spatial and Chromatic Modulation. *Color Research & Application* 51(5). [doi:10.1002/col.70122](https://doi.org/10.1002/col.70122). 색 노이즈, 점 크기, 밝기 차가 정답률을 좌우한다는 결과가 이 프로젝트의 실험과 같은 방향입니다.

## 라이선스

[MIT](LICENSE)
