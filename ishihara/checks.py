"""단위 검사.  python -m ishihara.checks"""
import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .model import CVD, C_BG, ColorCPPN, Struct, TwoColor, lab_params, lab_to_linrgb, make_clf, render, sample_colors, srgb
from .train import Cache, forward, struct_losses, unlikelihood


def main():
    # 1. CVD 행렬 행 합 = 1
    for k, M in CVD.items():
        assert torch.allclose(M.sum(1), torch.ones(3), atol=1e-5), k

    # 2. Lab → 선형 RGB
    assert torch.allclose(lab_to_linrgb(torch.tensor([100.0, 0, 0])), torch.ones(3), atol=1e-3)
    assert torch.allclose(lab_to_linrgb(torch.tensor([0.0, 0, 0])), torch.zeros(3), atol=1e-6)

    cache = Cache("cpu")
    # 3. gather 렌더: 배경 = C_bg, 원 i 내부 = C_lin[i]
    idx = cache.idx[:2]
    C = torch.rand(2, D.N, 3)
    I = render(C, idx)
    bg = idx[0] == D.N
    assert torch.allclose(I[0][:, bg], C_BG[:, None].expand(3, int(bg.sum())))
    u, v = torch.nonzero(idx[1] == 7)[0]
    assert torch.equal(I[1, :, u, v], C[1, 7])

    # 4. idx map: 모든 원이 픽셀 ≥ 1, 글자는 단위원 반지름 0.85 안
    for s in range(D.SEEDS):
        assert np.bincount(cache.idx[s].ravel().numpy(), minlength=D.N + 1)[:D.N].min() >= 1, s
    yy, xx = np.nonzero(cache.M.any(0))
    assert np.hypot(xx - D.CTR, yy - D.CTR).max() / D.CTR < 0.85

    # 5. p_Y ≈ 1 에서 L_c gradient 가 유한하고 0 이 아님
    l = torch.zeros(1, 100)
    l[0, 3] = 20.0
    l.requires_grad_(True)
    unlikelihood(l, torch.tensor([3])).backward()
    gy = l.grad[0, 3]
    assert torch.isfinite(gy) and gy > 0.99, gy

    # 6. 단색 이미지 → logits 유한
    h = make_clf().eval().requires_grad_(False)
    assert torch.isfinite(h(torch.full((1, 3, 256, 256), 0.5))).all()
    assert torch.isfinite(h(torch.zeros(1, 3, 256, 256))).all()

    # 7. φ 로 gradient 전달, 8. ψ 동결
    X, idx = cache.batch([3, 42], [0, 1])
    for g in (TwoColor(), ColorCPPN()):
        mu, sig = lab_params(g(X))
        _, C_lin = sample_colors(mu, sig, torch.randn_like(mu))
        I = srgb(render(C_lin, idx))
        F.cross_entropy(h(I), torch.tensor([3, 42])).backward()
        for n, p in g.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, n
    assert all(p.grad is None for p in h.parameters())

    # 9. Struct (Phase 1): 처음엔 P0 그대로 → 소프트 m ≈ 캐시 m, 겹침·경계 0, gradient 가 f_θ 와 색 둘 다로
    g = Struct()
    ys = torch.tensor([3, 42])
    X, idx = cache.batch(ys, [0, 1])
    _, _, I, aux = forward(g, X, idx, Mf=cache.Mf[ys])
    assert torch.equal(aux["x"], X[..., 0]) and torch.equal(aux["r"], X[..., 2])
    assert (aux["m"] - X[..., 4]).abs().mean() < 0.05, (aux["m"] - X[..., 4]).abs().mean()
    Lo, Lb, _, _ = struct_losses(aux)
    assert Lo.item() == 0 and Lb.item() == 0, (Lo, Lb)
    F.cross_entropy(h(srgb(I)), ys).backward()
    assert g.f.l3.weight.grad.abs().sum() > 0 and g.color.V.grad.abs().sum() > 0

    # sRGB 감마 0 근처 gradient 유한
    x = torch.zeros(4, requires_grad=True)
    srgb(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    print("checks: 9/9 통과 (+ 글자 크기, sRGB gradient)")


if __name__ == "__main__":
    main()
