"""시각화 1창.

python -m ishihara.gui --run runs/two_deutan
python -m ishihara.gui --run runs/two_deutan --snapshot out/gui.png   # 창 없이 PNG 로 저장
"""
import argparse
import csv
import glob
import os

import numpy as np
import torch

from . import data as D
from .model import TwoColor, load_frozen
from .train import CLF, CLF_IND, VIEWS, Cache, forward, latest_ckpt, load_gen, views

TITLE = {"normal": "정상", "protan": "protan", "deutan": "deutan", "gray": "회색"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/two_deutan")
    ap.add_argument("--snapshot")
    ap.add_argument("--digit", type=int, default=42)
    ap.add_argument("--seed", type=int, default=64)
    a = ap.parse_args()

    import matplotlib
    if a.snapshot:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Circle
    from matplotlib.widgets import Button, Slider, TextBox
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [n for n in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if n in have] or ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    torch.set_grad_enabled(False)
    cache = Cache("cpu")
    clfs = {k: load_frozen(p, "cpu") for k, p in [("h", CLF), ("ind", CLF_IND)] if os.path.exists(p)}
    st = {"Y": a.digit, "seed": a.seed, "E": 0, "g": None, "cvd": "deutan", "step": 0}

    def load_run():
        torch.manual_seed(0)
        path = latest_ckpt(a.run)
        if path:
            g, c = load_gen(path, "cpu")
            st["cvd"], st["step"] = c["cvd"], c["step"]
        else:
            g = TwoColor().eval()
        st["g"] = g

    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 0.85, 0.16], hspace=0.38, wspace=0.08,
                          left=0.04, right=0.96, top=0.93, bottom=0.03)
    ax_img = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax_cond = fig.add_subplot(gs[1, :2])
    ax_curve = fig.add_subplot(gs[1, 2:])
    for ax in ax_img + [ax_cond]:
        ax.set_xticks([]), ax.set_yticks([])
    ims = [ax.imshow(np.zeros((D.H, D.W, 3))) for ax in ax_img]
    current = {}

    def redraw(*_):
        Y, s = st["Y"], st["seed"]
        X, idx = cache.batch([Y], [s])
        torch.manual_seed(st["E"])
        _, _, I_lin, aux = forward(st["g"], X, idx, Mf=cache.Mf[[Y]])
        vs = views(I_lin, aux["paint"])
        st["geom"] = torch.stack([aux["x"][0], aux["y"][0], aux["r"][0]], -1).numpy() if "x" in aux else None
        batch = torch.cat([vs[v] for v in VIEWS])                     # [4,3,H,W]
        probs = {k: h(batch).softmax(1) for k, h in clfs.items()}
        for i, v in enumerate(VIEWS):
            img = vs[v][0].permute(1, 2, 0).numpy()
            current[v] = img
            ims[i].set_data(img)
            lines = [TITLE[v] + (" ★" if v == st["cvd"] else "")]
            ok_all = []
            for k, p in probs.items():
                pred = int(p[i].argmax())
                ok_all.append(pred == Y)
                lines.append(f"{k} {pred:>2}  p(Y)={p[i, Y]:.2f}")
            # 초록 = 이 보기의 목표 달성: 정상은 읽혀야, 목표 CVD·회색은 안 읽혀야. 다른 CVD 는 참고용(검정).
            want = {"normal": True, st["cvd"]: False, "gray": False}.get(v)
            met = [ok == want for ok in ok_all]
            color = "black" if want is None or not met else ("tab:green" if all(met) else "tab:red" if not any(met) else "tab:orange")
            ax_img[i].set_title("\n".join(lines) if clfs else lines[0] + "\n(분류기 없음)", fontsize=9, color=color)

        ax_cond.clear()
        ax_cond.set_xticks([]), ax_cond.set_yticks([])
        ax_cond.imshow(cache.D[Y], cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        P = cache.P_np[s] if st.get("geom") is None else st["geom"]     # Struct 면 옮겨진 원
        m = cache.feat[Y, s, :, 1].numpy()
        circ = [Circle((x / D.PX + D.CTR, y / D.PX + D.CTR), r / D.PX) for x, y, r in P]
        fc = np.zeros((D.N, 4))
        fc[:, 3] = 0.75 * m
        ax_cond.add_collection(PatchCollection(circ, facecolors=fc, edgecolors="0.35", linewidths=0.4))
        ax_cond.set_title(f"조건: D(빨강 = 글자 안) · 원 채움 = m   |   숫자 {Y}, seed {s}", fontsize=9)
        fig.canvas.draw_idle()

    def draw_curves():
        ax_curve.clear()
        path = f"{a.run}/log.csv"
        if not os.path.exists(path):
            ax_curve.text(0.5, 0.5, "로그 없음", ha="center", va="center", transform=ax_curve.transAxes)
            return
        rows = list(csv.DictReader(open(path)))
        if not rows:
            return
        col = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        ax_curve.plot(col["step"], col["L_n"], label="L_n", color="tab:blue")
        ax_curve.plot(col["step"], col["L_c"], label="L_c", color="tab:red")
        ax_curve.set_xlabel("step", fontsize=8)
        ax_curve.tick_params(labelsize=8)
        ax2 = ax_curve.twinx() if not hasattr(ax_curve, "_twin") else ax_curve._twin
        ax_curve._twin = ax2
        ax2.clear()
        ax2.plot(col["step"], col["acc_n"], "--", label="acc_n", color="tab:blue", alpha=0.6)
        ax2.plot(col["step"], col["acc_c"], "--", label="acc_c", color="tab:red", alpha=0.6)
        ax2.set_ylim(-0.02, 1.02)
        ax2.tick_params(labelsize=8)
        for ck in glob.glob(f"{a.run}/ckpt_*.pt"):
            ax_curve.axvline(int(ck.rsplit("_", 1)[1][:-3]), color="0.8", ls=":", lw=0.8)
        h1, l1 = ax_curve.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax_curve.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
        ax_curve.set_title(f"학습 곡선 ({a.run}, ckpt step {st['step']})", fontsize=9)

    # 컨트롤
    tb = TextBox(fig.add_axes([0.08, 0.035, 0.06, 0.04]), "숫자 ", initial=str(st["Y"]))
    sl = Slider(fig.add_axes([0.22, 0.045, 0.25, 0.025]), "seed ", 0, D.SEEDS - 1, valinit=st["seed"], valstep=1)
    b_e = Button(fig.add_axes([0.56, 0.03, 0.1, 0.05]), "E 재샘플")
    b_r = Button(fig.add_axes([0.68, 0.03, 0.1, 0.05]), "새로고침")
    b_s = Button(fig.add_axes([0.80, 0.03, 0.1, 0.05]), "PNG 저장")

    def labels():
        tb.label.set_text("숫자 (held-out) " if st["Y"] in D.HELD_OUT else "숫자 ")
        sl.valtext.set_text(f"{st['seed']}" + (" (eval)" if st["seed"] in D.EVAL_SEEDS else ""))

    def on_digit(text):
        try:
            y = int(text)
        except ValueError:
            y = -1
        if not 0 <= y < D.C:
            if text != str(st["Y"]):
                tb.set_val(str(st["Y"]))
            return
        if y != st["Y"]:
            st["Y"] = y
            labels()
            redraw()

    def on_seed(v):
        st["seed"] = int(v)
        labels()
        redraw()

    def on_e(_):
        st["E"] += 1
        redraw()

    def on_refresh(_):
        load_run()
        draw_curves()
        redraw()

    def on_save(_):
        os.makedirs("out", exist_ok=True)
        import matplotlib.image as mpimg
        base = f"out/{st['Y']}_s{st['seed']}_{st['step']}"
        mpimg.imsave(base + ".png", np.concatenate([current[v] for v in VIEWS], 1).clip(0, 1))
        mpimg.imsave(base + "_normal.png", current["normal"].clip(0, 1))
        print("saved", base + ".png")

    tb.on_submit(on_digit)
    sl.on_changed(on_seed)
    b_e.on_clicked(on_e)
    b_r.on_clicked(on_refresh)
    b_s.on_clicked(on_save)

    load_run()
    draw_curves()
    labels()
    redraw()
    if a.snapshot:
        os.makedirs(os.path.dirname(a.snapshot) or ".", exist_ok=True)
        fig.savefig(a.snapshot, dpi=110)
        print("snapshot", a.snapshot)
    else:
        plt.show()


if __name__ == "__main__":
    main()
