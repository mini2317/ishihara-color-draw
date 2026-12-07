"""숫자판 분류기 판독을 예측하는 점수 비교. 프로젝트 루트에서 -m experiments.visibility."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from ishihara import data as D
from ishihara.model import CVD, DEV, lab_params, lab_to_linrgb, load_frozen, render, srgb
from ishihara.train import linrgb_to_lab, load_gen

COUNTS = (250, 500, 1000, 2000)
VIEWS = ("normal", "protan", "deutan")
LAYOUTS_PER_COUNT = 12
PLATES_PER_LAYOUT = 20
PUBLIC_APP = Path("ishihara/web_template.html")


def browser_layouts(cases):
    source = PUBLIC_APP.read_text(encoding="utf-8")
    start = source.index("function mulberry32(")
    end = source.index("// ---------- 상태 ----------", start)
    script = f"const W = {D.W}, CTR = {D.CTR}, DEFAULT_COUNT = {D.N};\n" + source[start:end]
    script += "\nconsole.log(JSON.stringify(JSON.parse(process.argv[1]).map(([n,s]) => pack(s,n))));"
    return json.loads(subprocess.check_output(["node", "-e", script, json.dumps(cases)]))


def coarse_correlation(lab, ink, points, width):
    cells = (points[:, :2] * width / D.W).astype(int)
    cells = cells[:, 0] + width * cells[:, 1]
    area = points[:, 2] ** 2
    total = np.bincount(cells, weights=area, minlength=width**2)
    valid = total > 0
    weight = total[valid]

    def pool(values):
        return np.bincount(cells, weights=area * values, minlength=width**2)[valid] / weight

    mask = pool(ink)
    mask -= np.average(mask, weights=weight)
    value = np.column_stack([pool(channel) for channel in lab.T])
    value -= np.average(value, axis=0, weights=weight)
    correlation = (mask * weight) @ value / np.sqrt(
        (weight @ mask**2) * (weight @ value**2) + 1e-9
    )
    return np.linalg.norm(correlation)


def features(lab, ink, points):
    drawn, ground = lab[ink > 0.5], lab[ink < 0.5]
    if min(len(drawn), len(ground)) < 5:
        return None
    difference = drawn.mean(0) - ground.mean(0)
    variance = (drawn.var(0, ddof=1) + ground.var(0, ddof=1)) / 2
    separation = np.linalg.norm(difference) / np.sqrt(variance.sum() + 1e-9)
    return [
        np.log1p(separation),
        np.log1p(np.linalg.norm(difference)),
        np.log1p(abs(difference[0])),
        coarse_correlation(lab, ink, points, 8),
        coarse_correlation(lab, ink, points, 16),
        np.log(len(points) / D.N),
    ]


@torch.inference_mode()
def collect():
    rng = np.random.default_rng(2198)
    held_out = rng.permutation(D.C)[:20]
    training = np.setdiff1d(np.arange(D.C), held_out)
    cases = [(count, 1309 + i * 197) for count in COUNTS for i in range(LAYOUTS_PER_COUNT)]
    layouts = browser_layouts(cases)
    masks = D.load()["M"].reshape(D.C, -1)
    palettes = [load_gen(f"runs/two_{v}/ckpt_1500.pt", DEV)[0].V for v in VIEWS[1:]]
    classifiers = [load_frozen(f"ckpt/{name}.pt", DEV) for name in ("clf_ind", "clf0")]
    matrices = [torch.eye(3, device=DEV), *(CVD[v].to(DEV) for v in VIEWS[1:])]

    rows = []
    for i, ((count, seed), points) in enumerate(zip(cases, layouts, strict=True)):
        points = np.asarray(points)
        is_test = i % LAYOUTS_PER_COUNT >= 8
        digits = rng.choice(held_out if is_test else training, PLATES_PER_LAYOUT, replace=False)
        idx = D.idx_map(points)
        flat = idx.ravel()
        totals = np.bincount(flat, minlength=count + 1)[:count]
        assert totals.min() > 0, (count, seed)
        ink = np.stack([
            np.bincount(flat, weights=masks[digit], minlength=count + 1)[:count] / totals
            for digit in digits
        ])
        mixed = torch.as_tensor(ink[..., None], dtype=torch.float32, device=DEV)
        palette = torch.stack([palettes[j % 2] for j in range(PLATES_PER_LAYOUT)])
        mu, sigma = lab_params(mixed * palette[:, :1] + (1 - mixed) * palette[:, 1:])
        noise = rng.choice([0, .1, .25, .5, .75, 1, 1.5, 2], (PLATES_PER_LAYOUT, 1, 1))
        color_noise = torch.as_tensor(noise * rng.standard_normal(mu.shape), dtype=mu.dtype, device=DEV)
        rgb = lab_to_linrgb(mu + sigma * color_noise).clamp(0, 1)
        idx_tensor = torch.from_numpy(idx.astype(np.int64)).to(DEV).expand(PLATES_PER_LAYOUT, -1, -1)
        for view, matrix in zip(VIEWS, matrices, strict=True):
            dot_view = (rgb @ matrix.T).clamp(0, 1)
            background = (lab_to_linrgb(torch.tensor([95., 0., 0.], device=DEV)) @ matrix.T).clamp(0, 1)
            image = srgb(render(dot_view, idx_tensor, background))
            predictions = [(classifier(image).argmax(1).cpu().numpy() == digits) for classifier in classifiers]
            for j, lab in enumerate(linrgb_to_lab(dot_view).cpu().numpy()):
                values = features(lab, ink[j], points)
                if values is not None:
                    rows.append((is_test, count, seed, view, values, *[int(p[j]) for p in predictions]))
        print(f"{i + 1}/{len(cases)} {count} dots · {len(rows)} scores", flush=True)
    return rows


def fit(x, y):
    average, scale = x.mean(0), x.std(0).clip(min=1e-6)
    design = np.column_stack([np.ones(len(x)), (x - average) / scale])

    def objective(w):
        z = design @ w
        return np.mean(np.logaddexp(0, z) - y * z) + .002 * (w[1:] @ w[1:])

    result = minimize(objective, np.zeros(design.shape[1]), method="BFGS")
    assert result.success, result.message
    weights = result.x[1:] / scale
    return np.r_[result.x[0] - average @ weights, weights]


def metrics(y, p):
    positive = y.sum()
    assert 0 < positive < len(y)
    ranks = rankdata(p)
    auc = (ranks[y == 1].sum() - positive * (positive + 1) / 2) / (positive * (len(y) - positive))
    return {"n": len(y), "positive": int(positive), "brier": float(np.mean((p - y)**2)), "auc": float(auc)}


def evaluate(rows, write_weights):
    _, counts, _, views, data, ind, cross = map(np.asarray, zip(*rows, strict=True))
    held = np.array([r[0] for r in rows], dtype=bool)
    for name, columns in (("mean_only", [0]), ("area_and_color", [0, 1, 2, 5]), ("spatial", list(range(6)))):
        weights = fit(data[~held][:, columns], ind[~held])
        probability = expit(weights[0] + data[:, columns] @ weights[1:])
        print(name, json.dumps({
            "fit": metrics(ind[~held], probability[~held]),
            "held_ind": metrics(ind[held], probability[held]),
            "held_cross": metrics(cross[held], probability[held]),
            "counts": {int(n): metrics(ind[held & (counts == n)], probability[held & (counts == n)]) for n in COUNTS},
            "color_views": metrics(ind[held & (views != "normal")], probability[held & (views != "normal")]),
        }))
        if name == "spatial":
            for low_or_high, selected in (("below_20", held & (probability < .2)), ("at_least_80", held & (probability >= .8))):
                print(low_or_high, int(selected.sum()), "read", int(ind[selected].sum()))
            if write_weights:
                Path("ishihara/visibility_weights.json").write_text(
                    json.dumps(weights.round(10).tolist()) + "\n", encoding="utf-8"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-weights", action="store_true", help="브라우저용 점수 계수 갱신")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(collect(), args.write_weights)
