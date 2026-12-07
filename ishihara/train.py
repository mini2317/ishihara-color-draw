"""분류기 사전학습 / 생성기 학습 / 평가.

python -m ishihara.train clf  --seed 0 --out ckpt/clf0.pt
python -m ishihara.train clf  --seed 1 --out ckpt/clf_ind.pt
python -m ishihara.train gen  --name two_deutan --cvd deutan            # 기본 = TwoColor (숫자 12개)
python -m ishihara.train gen  --name x --model cppn --steps 5000         # CPPN (r, m)
python -m ishihara.train eval --run runs/two_deutan
"""
import argparse
import csv
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .model import (C_BG, DEV, GRAY, ColorCPPN, Struct, TwoColor, apply_cvd, lab_params, lab_to_linrgb, load_frozen,
                    make_clf, render, sample_colors, srgb)

CLF, CLF_IND = "ckpt/clf0.pt", "ckpt/clf_ind.pt"
AMP = DEV == "cuda"  # T4 등 CUDA 에서만 fp16 autocast. MPS/CPU 는 fp32 그대로.


def autocast():
    return torch.autocast(DEV, torch.float16, enabled=AMP)
VIEWS = ["normal", "protan", "deutan", "gray"]


class Cache:
    """cache/ishihara.npz 를 device 텐서로. 학습 중 디스크 I/O 없음."""

    def __init__(s, dev=DEV):
        c = D.load()
        s.dev = dev
        s.P = torch.from_numpy(c["P"]).to(dev)                              # [S,N,3]
        s.idx = torch.from_numpy(c["idx"].astype(np.int64)).to(dev)         # [S,H,W]
        s.feat = torch.from_numpy(c["feat"]).to(dev)                        # [100,S,N,2]
        s.M, s.D, s.P_np = c["M"], c["D"], c["P"]
        s.Mf = torch.from_numpy(c["M"].reshape(D.C, -1).astype(np.float32)).to(dev)  # [100,H·W], 소프트 m 용

    def batch(s, ys, seeds):
        ys = torch.as_tensor(ys, device=s.dev)
        seeds = torch.as_tensor(seeds, device=s.dev)
        X = torch.cat([s.P[seeds], s.feat[ys, seeds]], -1)                   # [B,N,5]
        return X, s.idx[seeds]


# ---------- 분류기 ----------

def linrgb_to_lab(rgb):
    M = torch.linalg.inv(torch.tensor([[3.2404542, -1.5371385, -0.4985314],
                                       [-0.9692660, 1.8760108, 0.0415560],
                                       [0.0556434, -0.2040259, 1.0572252]])).to(rgb)
    xyz = rgb @ M.T / torch.tensor([0.95047, 1.0, 1.08883]).to(rgb)
    d = 6 / 29
    f = torch.where(xyz > d ** 3, xyz.clamp_min(1e-9) ** (1 / 3), xyz / (3 * d * d) + 4 / 29)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def palettes(B, dev, min_de=20.0):
    """정상 시야 ΔE76 ≥ min_de 인 (전경, 배경) Lab 쌍. sRGB 균등 샘플이라 거의 gamut 안."""
    out = torch.empty(B, 2, 3, device=dev)
    todo = torch.arange(B, device=dev)
    while len(todo):
        lab = linrgb_to_lab(torch.rand(len(todo), 2, 3, device=dev) ** 2.2)
        ok = (lab[:, 0] - lab[:, 1]).norm(dim=-1) >= min_de
        out[todo[ok]] = lab[ok]
        todo = todo[~ok]
    return out


def dot_images(cache, ys, seeds):
    """v0.3 §5.4 점묘 숫자: m>0.5 → 전경, 나머지 배경, 원별 Lab jitter. 생성기와 같은 render()."""
    X, idx = cache.batch(ys, seeds)
    B = len(ys)
    pal = palettes(B, cache.dev)
    fg = (X[..., 4:5] > 0.5)
    lab = torch.where(fg, pal[:, None, 0], pal[:, None, 1])
    jit = torch.tensor([4.0, 6.0, 6.0], device=cache.dev) * torch.rand(B, 1, 1, device=cache.dev) * 1.5
    C_lin = lab_to_linrgb(lab + jit * torch.randn_like(lab)).clamp(0, 1)
    I = srgb(render(C_lin, idx))
    return (I + 0.02 * torch.randn_like(I)).clamp(0, 1)


def train_clf(a):
    torch.manual_seed(a.seed)
    cache = Cache()
    h = make_clf().to(DEV)
    opt = torch.optim.AdamW(h.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
    scaler = torch.amp.GradScaler(enabled=AMP)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ys = torch.randint(0, D.C, (a.batch,))
        seeds = torch.randint(0, len(D.TRAIN_SEEDS), (a.batch,))
        with torch.no_grad():
            x = dot_images(cache, ys, seeds)
        with autocast():
            loss = F.cross_entropy(h(x).float(), ys.to(DEV))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    h.eval()
    torch.manual_seed(1234)  # 평가용 팔레트는 학습과 다른 난수
    correct = total = 0
    with torch.no_grad():
        for s in D.EVAL_SEEDS:
            ys = torch.arange(D.C)
            pred = h(dot_images(cache, ys, torch.full((D.C,), s))).argmax(1).cpu()
            correct += (pred == ys).sum().item()
            total += D.C
    print(f"val acc (seed 64–79, 새 팔레트) {correct / total:.4f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(h.state_dict(), a.out)


# ---------- 생성기 ----------

def unlikelihood(logits, Y):
    """−log(1 − p_Y) = softplus(ℓ_Y − LSE_{k≠Y} ℓ_k).  v0.3 §6.1"""
    l = logits.float()
    target = l.gather(1, Y[:, None]).squeeze(1)
    mask = F.one_hot(Y, num_classes=l.size(1)).bool()
    other = l.masked_fill(mask, -torch.inf).logsumexp(1)
    return F.softplus(target - other).mean()


def gamut(C_raw):
    return (F.relu(-C_raw) ** 2 + F.relu(C_raw - 1) ** 2).mean()


# ---------- Phase 1 소프트 렌더 (Struct 전용) ----------
PATCH, TAU = 34, 0.5        # 원 하나가 닿는 픽셀 창 (px): 반지름 9.2 + 가장자리 < 17.  가장자리 폭 τ (px)
RHO_MIN = 0.56              # 원판 점유율 하한. P0 패킹 값
_OFF = torch.arange(PATCH) - PATCH // 2


def patches(x, y, r):
    """원마다 현재 중심 둘레 PATCH² 픽셀에서 α = sigmoid((r − 거리)/τ).  → flat [B,N,P] 픽셀 번호, α [B,N,P]"""
    B, N = x.shape
    off = _OFF.to(x.device)
    cu = (y / D.PX + D.CTR).detach().round().long()[..., None, None] + off[:, None]      # 행 [B,N,P,1]
    cv = (x / D.PX + D.CTR).detach().round().long()[..., None, None] + off[None, :]      # 열 [B,N,1,P]
    cu, cv = cu.expand(B, N, PATCH, PATCH).reshape(B, N, -1), cv.expand(B, N, PATCH, PATCH).reshape(B, N, -1)
    inside = (cu >= 0) & (cu < D.H) & (cv >= 0) & (cv < D.W)
    dist = (((cv - D.CTR) * D.PX - x[..., None]) ** 2 + ((cu - D.CTR) * D.PX - y[..., None]) ** 2 + 1e-12).sqrt()
    a = torch.sigmoid((r[..., None] - dist) / (TAU * D.PX)) * inside
    return cu.clamp(0, D.H - 1) * D.W + cv.clamp(0, D.W - 1), a


def soft_render(flat, a, S, C, C_bg=None):
    """Σα 가 1 을 넘는 곳(겹침)은 Σα 로 나눠 섞고, 남은 1 − Σα 는 배경.  C [B,N,3] → [B,3,H,W]"""
    B = C.shape[0]
    bg = (C_BG if C_bg is None else C_bg).to(C)
    num = C.new_zeros(B, D.H * D.W, 3).scatter_add_(
        1, flat.flatten(1)[..., None].expand(-1, -1, 3), (a[..., None] * C[:, :, None]).flatten(1, 2))
    I = num / S.clamp_min(1)[..., None] + (1 - S.clamp(max=1))[..., None] * bg
    return I.view(B, D.H, D.W, 3).permute(0, 3, 1, 2)


def forward(g, X, idx, E=None, Mf=None):
    """→ C_raw, C_lin, I_lin, aux.  aux["paint"](C) = 같은 기하로 다른 색 렌더 (회색 보기용).
    Struct 는 Mf (숫자 마스크 [B,H·W]) 가 필요하고 aux 에 x, y, r, S(덮임) 를 남긴다."""
    aux = {}
    if isinstance(g, Struct):
        x, y, r = g.geometry(X)
        flat, a = patches(x, y, r)
        S = a.new_zeros(a.shape[0], D.H * D.W).scatter_add_(1, flat.flatten(1), a.flatten(1))
        m = (a * Mf.gather(1, flat.flatten(1)).view_as(a)).sum(-1) / a.sum(-1).clamp_min(1e-6)   # 소프트 m
        V = g.color(torch.stack([x, y, r, X[..., 3], m], -1))
        aux.update(x=x, y=y, r=r, S=S, m=m, paint=lambda C: soft_render(flat, a, S, C))
    else:
        V = g(X)
        aux["paint"] = lambda C: render(C, idx)
    mu, sig = lab_params(V)
    E = torch.randn_like(mu) if E is None else E
    C_raw, C_lin = sample_colors(mu, sig, E)
    return C_raw, C_lin, aux["paint"](C_lin), aux


_uu, _vv = np.mgrid[:D.H, :D.W]
DISK = torch.from_numpy(((_uu - D.CTR) ** 2 + (_vv - D.CTR) ** 2 <= D.CTR ** 2).ravel().astype(np.float32))


def struct_losses(aux):
    """v0.3 §6.2. 길이는 px 단위. → L_overlap, L_boundary, L_cover, (겹침 평균 px, 최대 px, 점유율 ρ)"""
    P = torch.stack([aux["x"], aux["y"]], -1) / D.PX
    R = aux["r"] / D.PX
    N = P.shape[1]
    dist = ((P[:, :, None] - P[:, None]) ** 2).sum(-1).add(1e-9).sqrt()
    ov = F.relu(R[:, :, None] + R[:, None] - dist).triu(1)                    # [B,N,N] 상삼각만
    L_ov = (ov ** 2).sum((1, 2)).mean() / N
    L_bd = (F.relu(P.norm(dim=-1) + R - (D.CTR - 1)) ** 2).mean()
    disk = DISK.to(P.device)
    rho = (aux["S"].clamp(max=1) * disk).sum(1) / disk.sum()
    L_cov = (F.relu(RHO_MIN - rho) ** 2).mean()
    nz = ov[ov > 0]
    return L_ov, L_bd, L_cov, (nz.mean().item() if len(nz) else 0.0, ov.max().item(), rho.mean().item())


def train_gen(a):
    torch.manual_seed(a.seed)
    cache = Cache()
    h = load_frozen(CLF)
    g = {"two": TwoColor, "cppn": ColorCPPN, "struct": Struct}[a.model]().to(DEV)
    if a.model == "struct":   # 색 12개는 TwoColor 와 같은 lr, f_θ 는 CPPN lr
        opt = torch.optim.Adam([{"params": g.color.parameters(), "lr": a.lr or 0.02},
                                {"params": g.f.parameters(), "lr": a.lr or 1e-3}])
    else:
        opt = torch.optim.Adam(g.parameters(), a.lr or (0.02 if a.model == "two" else 1e-3))
    scaler = torch.amp.GradScaler(enabled=AMP)
    run = f"runs/{a.name}"
    os.makedirs(run, exist_ok=True)
    f = open(f"{run}/log.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["step", "L_n", "L_c", "L_gamut", "acc_n", "acc_c", "pY_n", "pY_c", "gnorm_phi",
                "L_overlap", "L_boundary", "L_cover", "ov_mean_px", "ov_max_px", "rho"])
    train_digits = torch.tensor(D.TRAIN_DIGITS)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        ys = train_digits[torch.randint(0, len(train_digits), (a.batch,))]
        seeds = torch.randint(0, len(D.TRAIN_SEEDS), (a.batch,))
        X, idx = cache.batch(ys, seeds)
        Y = ys.to(DEV)
        C_raw, C_lin, I_lin, aux = forward(g, X, idx, Mf=cache.Mf[ys.to(DEV)])
        with autocast():
            ln, lc = h(srgb(I_lin)).float(), h(apply_cvd(I_lin, a.cvd)).float()
        Ln, Lc, Lg = F.cross_entropy(ln.float(), Y), unlikelihood(lc, Y), gamut(C_raw)
        L = Ln + a.lam_c * Lc + a.lam_g * Lg
        st = [0.0] * 6
        if "S" in aux:
            Lo, Lb, Lv, stat = struct_losses(aux)
            L = L + a.lam_s * (Lo + Lb + 10 * Lv)   # px² 단위 겹침·경계, 점유율은 ×10 으로 비슷한 크기
            st = [Lo.item(), Lb.item(), Lv.item(), *stat]
        opt.zero_grad()
        scaler.scale(L).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(g.parameters(), float("inf"))
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0:
            with torch.no_grad():
                pn, pc = ln.softmax(1), lc.softmax(1)
                row = [step, Ln.item(), Lc.item(), Lg.item(),
                       (ln.argmax(1) == Y).float().mean().item(), (lc.argmax(1) == Y).float().mean().item(),
                       pn.gather(1, Y[:, None]).mean().item(), pc.gather(1, Y[:, None]).mean().item(), gn.item(), *st]
            w.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
            f.flush()
            if step % 500 == 0:
                print(f"step {step} L_n {row[1]:.3f} L_c {row[2]:.3f} acc_n {row[4]:.2f} acc_c {row[5]:.2f} "
                      + (f"ov {st[3]:.2f}/{st[4]:.2f}px ρ {st[5]:.3f} " if "S" in aux else "") + f"{time.time() - t0:.0f}s", flush=True)
        if step % 500 == 0:
            torch.save({"phi": g.state_dict(), "cvd": a.cvd, "step": step, "cols": g.cols, "model": a.model}, f"{run}/ckpt_{step}.pt")
    f.close()


# ---------- 평가 ----------

def load_gen(path, device=DEV):
    """체크포인트 → (g, ckpt). cols 가 없는 옛 체크포인트(deutan_v1)는 5개 입력 전부."""
    ck = torch.load(path, map_location=device)
    kind = ck.get("model", "cppn")
    g = (Struct() if kind == "struct" else TwoColor() if kind == "two" else ColorCPPN(ck.get("cols", (0, 1, 2, 3, 4)))).to(device)
    g.load_state_dict(ck["phi"])
    return g.eval(), ck


def latest_ckpt(run):
    cks = glob.glob(f"{run}/ckpt_*.pt")
    return max(cks, key=lambda p: int(p.rsplit("_", 1)[1][:-3])) if cks else None


def views(I_lin, paint):
    """GUI 와 평가가 같이 쓰는 4개 보기 (sRGB). paint = forward 의 aux["paint"] (같은 기하로 회색 칠하기)."""
    gray = paint(GRAY.to(I_lin).expand(I_lin.shape[0], D.N, 3))
    return {"normal": srgb(I_lin), "protan": apply_cvd(I_lin, "protan"),
            "deutan": apply_cvd(I_lin, "deutan"), "gray": srgb(gray)}


def evaluate(a):
    g, ck = load_gen(latest_ckpt(a.run))
    cache = Cache()
    clfs = {"h_psi": load_frozen(CLF), "h_ind": load_frozen(CLF_IND)}
    held = torch.tensor([y in D.HELD_OUT for y in range(D.C)])
    hits = {(c, v): [] for c in clfs for v in VIEWS}
    torch.manual_seed(0)
    with torch.no_grad():
        for s in D.EVAL_SEEDS:
            ys = torch.arange(D.C)
            X, idx = cache.batch(ys, torch.full((D.C,), s))
            _, _, I_lin, aux = forward(g, X, idx, Mf=cache.Mf[ys.to(cache.dev)])
            for v, img in views(I_lin, aux["paint"]).items():
                for c, h in clfs.items():
                    hits[(c, v)].append((h(img).argmax(1).cpu() == ys))
    lines = [f"run {a.run}  ckpt step {ck['step']}  목표 CVD {ck['cvd']}  (seed 64–79 × 숫자 100)",
             f"{'':8}{'view':8}{'all':>7}{'train숫자':>10}{'held-out':>10}"]
    for (c, v), hs in hits.items():
        hs = torch.stack(hs)                       # [seeds, 100]
        lines.append(f"{c:8}{v:8}{hs.float().mean():7.3f}{hs[:, ~held].float().mean():10.3f}"
                     f"{hs[:, held].float().mean():10.3f}")
    out = "\n".join(lines)
    print(out)
    open(f"{a.run}/eval.txt", "w").write(out + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clf")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default=CLF)
    c.add_argument("--steps", type=int, default=3000)
    c.add_argument("--batch", type=int, default=64)
    g = sub.add_parser("gen")
    g.add_argument("--name", required=True)
    g.add_argument("--cvd", default="deutan", choices=["deutan", "protan"])
    g.add_argument("--steps", type=int, default=1500)   # TwoColor·CPPN 모두 500 step 전후 수렴
    g.add_argument("--batch", type=int, default=16)
    g.add_argument("--lr", type=float, default=None)    # 기본: two 0.02, cppn 1e-3
    g.add_argument("--lam_c", type=float, default=1.0)
    g.add_argument("--lam_g", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--lam_s", type=float, default=1.0)  # 구조 손실 (struct 만)
    g.add_argument("--model", default="two", choices=["two", "cppn", "struct"])  # two = 숫자 12개 (기본)
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    a = p.parse_args()
    {"clf": train_clf, "gen": train_gen, "eval": evaluate}[a.cmd](a)
