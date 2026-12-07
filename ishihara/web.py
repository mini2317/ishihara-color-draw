"""그리기 GUI (브라우저 한 파일, 서버·학습 없음).

python -m ishihara.web      → app/index.html
학습된 TwoColor 색 (runs/two_protan, runs/two_deutan) 과 CVD 행렬을 HTML 안에 넣는다. 점 배치는 브라우저가 시드로 만든다.
"""
import json
import os
from pathlib import Path

from . import data as D
from .model import CVD
from .train import latest_ckpt, load_gen

RUNS = {"protan": "runs/two_protan", "deutan": "runs/two_deutan"}
OUT = "app/index.html"


def main():
    data = {
        "models": {k: load_gen(latest_ckpt(p), "cpu")[0].V.detach().tolist() for k, p in RUNS.items()},
        "W": D.W,
        "cvd": {k: v.tolist() for k, v in CVD.items()},
        "visibility": json.loads(Path(__file__).with_name("visibility_weights.json").read_text(encoding="utf-8")),
    }
    tpl = open(os.path.join(os.path.dirname(__file__), "web_template.html"), encoding="utf-8").read()
    assert "/*DATA*/null" in tpl
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print("saved", OUT, f"({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    main()
