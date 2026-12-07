"""TwoColor(기본 생성기)·ColorCPPN, Lab→RGB, gather 렌더, CVD 행렬, 분류기."""
import torch
import torch.nn as nn
import torchvision

DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

_D65 = torch.tensor([0.95047, 1.0, 1.08883])
_XYZ2RGB = torch.tensor([[3.2404542, -1.5371385, -0.4985314],
                         [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]])
# Machado et al. (2009), severity 1.0, 선형 RGB
CVD = {
    "protan": torch.tensor([[0.152286, 1.052583, -0.204868],
                            [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deutan": torch.tensor([[0.367322, 0.860646, -0.227968],
                            [0.280085, 0.672501, 0.047413],
                            [-0.011820, 0.042940, 0.968881]]),
}
SIG_MIN = torch.tensor([0.5, 0.5, 0.5])
SIG_MAX = torch.tensor([12.0, 20.0, 20.0])


def lab_to_linrgb(lab):
    """CIELAB (D65) → 선형 sRGB. [..., 3]"""
    L, a, b = lab.unbind(-1)
    fy = (L + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], -1)
    d = 6 / 29
    xyz = torch.where(f > d, f ** 3, 3 * d * d * (f - 4 / 29)) * _D65.to(lab)
    return xyz @ _XYZ2RGB.to(lab).T


def srgb(x):
    """선형 → sRGB 감마. 0 근처 pow 의 NaN gradient 를 막으려고 clamp."""
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


def apply_cvd(I_lin, kind):
    """I_lin [B,3,H,W] → 색각 이상 시뮬레이션 sRGB."""
    M = CVD[kind].to(I_lin)
    return srgb(torch.einsum("kc,bchw->bkhw", M, I_lin).clamp(0, 1))


C_BG = lab_to_linrgb(torch.tensor([95.0, 0.0, 0.0]))
GRAY = lab_to_linrgb(torch.tensor([60.0, 0.0, 0.0]))


# X 열: 0 x, 1 y, 2 r, 3 d, 4 m.  위치(x, y)와 거리(d)를 주면 원판 전체에 명도 기울기(글자 둘레 halo)가
# 생겨 숫자 윤곽이 새어 나온다. 그래서 기본 입력은 (r, m)뿐.
COLOR_IN = (2, 4)


class ColorCPPN(nn.Module):
    def __init__(s, cols=COLOR_IN, out=6):
        super().__init__()
        s.cols = list(cols)
        s.l1, s.l2, s.l3 = nn.Linear(len(s.cols), 128), nn.Linear(128, 64), nn.Linear(64, out)

    def forward(s, X):                              # X [B,N,5] → [B,N,out]
        a, b, c, d = s.l1(X[..., s.cols]).chunk(4, -1)
        h = torch.cat([a.sin(), (-b * b).exp(), c.tanh(), d], -1)
        return s.l3(s.l2(h).tanh())


class TwoColor(nn.Module):
    """기본 생성기: 글자색·배경색 분포 V 두 개(숫자 12개)를 m 으로 섞는다."""
    cols = [4]

    def __init__(s):
        super().__init__()
        s.V = nn.Parameter(0.1 * torch.randn(2, 6))

    def forward(s, X):                              # X [B,N,5] → [B,N,6]
        m = X[..., 4:5]
        return m * s.V[0] + (1 - m) * s.V[1]


# ---------- Phase 1: 점 위치·크기 학습 ----------
ALPHA, BETA = 0.04, 0.35    # 이동 ≤ 0.04 좌표 (≈ 5px), 반지름 × [0.70, 1.42]


class Struct(nn.Module):
    """f_θ (CPPN 은닉층 재사용, 입력 x, y, r, d, m → 3) 로 점을 옮기고 키운 뒤 TwoColor 로 칠한다.
    f_θ 마지막 층 0 초기화 → 처음엔 P0 그대로."""
    cols = None

    def __init__(s):
        super().__init__()
        s.f = ColorCPPN((0, 1, 2, 3, 4), out=3)
        nn.init.zeros_(s.f.l3.weight)
        nn.init.zeros_(s.f.l3.bias)
        s.color = TwoColor()

    def geometry(s, X):                             # X [B,N,5] → x, y, r 각 [B,N] (좌표 단위)
        v = s.f(X).tanh()
        return X[..., 0] + ALPHA * v[..., 0], X[..., 1] + ALPHA * v[..., 1], X[..., 2] * (BETA * v[..., 2]).exp()


def lab_params(V):
    """V [B,N,6] → μ, σ (Lab) 각 [B,N,3].  v0.3 §4.2"""
    Vm, Vs = V.split(3, -1)
    mu = torch.stack([100 * Vm[..., 0].sigmoid(), 80 * Vm[..., 1].tanh(), 80 * Vm[..., 2].tanh()], -1)
    sig = SIG_MIN.to(V) + (SIG_MAX - SIG_MIN).to(V) * Vs.sigmoid()
    return mu, sig


def sample_colors(mu, sig, E):
    """재매개변수 샘플. → C_raw (clip 전), C_lin (clip 후)."""
    C_raw = lab_to_linrgb(mu + sig * E)
    return C_raw, C_raw.clamp(0, 1)


def render(C_lin, idx, C_bg=None):
    """하드 gather 렌더. C_lin [B,N,3], idx [B,H,W] long (배경 = N) → I_lin [B,3,H,W]"""
    B = C_lin.shape[0]
    bg = (C_BG if C_bg is None else C_bg).to(C_lin)
    pal = torch.cat([C_lin, bg.expand(B, 1, 3)], 1)
    I_lin = pal[torch.arange(B, device=C_lin.device)[:, None, None], idx]
    return I_lin.permute(0, 3, 1, 2)


def make_clf():
    return torchvision.models.resnet18(num_classes=100)


def load_frozen(path, device=DEV):
    """동결 규약 v0.3 §5.3: eval + requires_grad False, forward 는 no_grad 로 감싸지 않는다."""
    h = make_clf()
    h.load_state_dict(torch.load(path, map_location="cpu"))
    return h.to(device).eval().requires_grad_(False)
