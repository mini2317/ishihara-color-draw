"""숫자 → M, D / 원 패킹 P0 / idx map / 원별 (d, m) 캐시.

python -m ishihara.data   # cache/ishihara.npz 생성
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

H = W = 256
N = 500
C = 100
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_SIZE = 160          # "88" 이 단위원 반지름 0.8 안에 들어가는 최대 크기 (글자 높이 ≈ 0.45H)
SEEDS = 80
TRAIN_SEEDS, EVAL_SEEDS = list(range(64)), list(range(64, 80))
HELD_OUT = [17, 27, 37, 47, 57, 67, 70, 77, 87, 97]
TRAIN_DIGITS = [y for y in range(C) if y not in HELD_OUT]
CACHE = "cache/ishihara.npz"
PX = 2 / (W - 1)         # 픽셀 1개 = 좌표 단위 PX
CTR = (W - 1) / 2        # 원판 중심 (px)


def digit_mask(y):
    img = Image.new("L", (W, H), 0)
    font = ImageFont.truetype(FONT, FONT_SIZE)
    ImageDraw.Draw(img).text((CTR, CTR), str(y), fill=255, font=font, anchor="mm")
    return np.asarray(img) > 127


def sdf(mask):
    """글자 안쪽 +, 바깥 −, 좌표 단위, [-1, 1] clip."""
    d = distance_transform_edt(mask) - distance_transform_edt(~mask)
    return np.clip(d * PX, -1, 1).astype(np.float32)


def pack(seed, n=N, r_lo=2.0, r_max=6.5, r_min=1.5, gap=1.0, cand=512):
    """큰 반지름부터 랜덤 순차 배치. 실패하면 반지름을 줄여 재시도. 반환 [n,3] (cx, cy, r) px."""
    rng = np.random.default_rng(seed)
    R = CTR - 1
    radii = np.sort(rng.uniform(r_lo, r_max, n))[::-1]
    out = np.zeros((n, 3))
    for k, r in enumerate(radii):
        while True:
            # ponytail: 후보 cand개를 한 번에 검사하는 O(k) 거리 계산. N=500 이라 충분.
            t = rng.uniform(0, 2 * np.pi, cand)
            s = np.sqrt(rng.uniform(0, 1, cand)) * (R - r)
            p = np.stack([CTR + s * np.cos(t), CTR + s * np.sin(t)], 1)
            if k:
                dist = np.linalg.norm(p[:, None] - out[None, :k, :2], axis=-1)
                ok = (dist >= out[None, :k, 2] + r + gap).all(1)
            else:
                ok = np.ones(cand, bool)
            if ok.any():
                out[k] = (*p[ok.argmax()], r)
                break
            if r <= r_min:
                raise RuntimeError(f"seed {seed}: {k}개에서 막힘")
            r = max(r * 0.9, r_min)
    return out


def idx_map(P_px):
    """픽셀 중심이 원 i 안이면 i, 아니면 원의 개수."""
    idx = np.full((H, W), len(P_px), np.int16)
    for i, (cx, cy, r) in enumerate(P_px):
        u0, u1 = int(cy - r), int(np.ceil(cy + r)) + 1
        v0, v1 = int(cx - r), int(np.ceil(cx + r)) + 1
        uu, vv = np.mgrid[u0:u1, v0:v1]
        idx[u0:u1, v0:v1][(vv - cx) ** 2 + (uu - cy) ** 2 <= r * r] = i
    return idx


def circle_feat(D, M, P_px, idx):
    """원별 (d, m) [N, 2]."""
    cy = np.clip(np.rint(P_px[:, 1]).astype(int), 0, H - 1)
    cx = np.clip(np.rint(P_px[:, 0]).astype(int), 0, W - 1)
    flat = idx.ravel().astype(np.int64)
    cnt = np.bincount(flat, minlength=N + 1)[:N]
    m = np.bincount(flat, weights=M.ravel(), minlength=N + 1)[:N] / np.maximum(cnt, 1)
    return np.stack([D[cy, cx], m], 1).astype(np.float32)


def build():
    Ms = np.stack([digit_mask(y) for y in range(C)])
    Ds = np.stack([sdf(m) for m in Ms])
    Pp, idx = [], []
    for s in range(SEEDS):
        try_seed = s
        while True:  # v0.3 §2.2: 실패한 seed 는 다시 생성
            try:
                p = pack(try_seed)
                break
            except RuntimeError:
                try_seed += 1000
        Pp.append(p)
        idx.append(idx_map(p))
    Pp, idx = np.stack(Pp), np.stack(idx)
    feat = np.stack([[circle_feat(Ds[y], Ms[y], Pp[s], idx[s]) for s in range(SEEDS)] for y in range(C)])
    P = np.concatenate([(Pp[..., :2] - CTR) * PX, Pp[..., 2:] * PX], -1).astype(np.float32)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, M=Ms, D=Ds, P=P, idx=idx, feat=feat)
    cover = (idx < N).mean(axis=(1, 2)) / (np.pi / 4)
    print(f"saved {CACHE}: P{P.shape} idx{idx.shape} feat{feat.shape}, 원판 점유율 평균 {cover.mean():.3f}")


def load():
    return dict(np.load(CACHE))


if __name__ == "__main__":
    build()
