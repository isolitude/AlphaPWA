#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""共振传播子（线形因子）$f_R(s)$ —— 逐式复刻 `kk_dis/run/base_functions.py`。

为什么单独一个文件
------------------
`case.py`（生成参数表）与 `likelihood.py`（拟合）都要知道"某种传播子需要
哪几个参数"，而不是各写一份 if/elif。所以这里同时是

  * **公式表**：`PROPAGATORS[kind] = (函数, 需要的参数名, 说明)`；
  * **参数表**：同一份 `required(kind)` 决定 `free_params.toml` 里生成哪些行；
  * **求值器**：`evaluate(kind, params, s, np)` 同时吃 numpy 与 jax。

与 `kk_dis` 的对应关系
----------------------
`kk_dis` 用 dplex（`[实部, 虚部]` 纵向叠加）表示复数；这里直接用复数
（缓存是复的、耦合 $g_i$ 是复的，公式逐式等价）：

| `kk_dis/run/base_functions.py` | 这里 | 差别 |
|---|---|---|
| `BW(m_, w_, Sbc)` | `bw` | 无 |
| `BW_relativity(m_, w_, Sbc)` | `bw_relativity` | 无 |
| `flatte980(m_, g_pipi, rg, Sbc)` | `flatte980` | 无 |
| `flatte1270(m_, w_, Sbc)` | `flatte1270` | 无 |
| `flatte500(m_, b1..b5, Sbc)` | `flatte500` | 无 |

`Sbc`（= $s_{bc}$，该子系统不变质量的**平方**）在这里叫 `s`，因为它
**逐事例**取值；用哪个子系统由 `resonances_config.toml` 的
`s = "<节点名>"` 指定（见 `agent/likelihood/build/case.py` 的 `stage_params`）。

⚠️ 分母的**约定**：`kk_dis` 的 `BW` 是 $1/(m^2-s-im\Gamma)$，即 $s$ 是 $m^2$
量纲。所以 `s` 必须传**平方不变质量**，不是不变质量。`likelihood.py` 里
`s_of_node()` 就是用 `E^2-|p|^2` 算的，不要在那里顺手开根号。
"""
from __future__ import annotations

#: 常数（与 `kk_dis/run/base_functions.py` 逐位相同）
M_K = 0.493677
M_PI = 0.13957061
M_PI_500 = 0.139556995
MPI2D2 = 0.009739946882


# --------------------------------------------------------------- 形状函数
# 约定：`s` 是 `(N,)` 的实数组（不变质量的平方），返回 complex `(N,)`。
# `np` 由调用方传入（拟合侧是 jax.numpy，独立校验侧是 numpy），这样
# `agent/likelihood/verify/verify_math.py` 的"纯 numpy 重算"仍然是真的 numpy。
def bw(np, s, mass, width):
    r"""Breit-Wigner $1/(m^2-s-\mathrm{i}m\Gamma)$。"""
    return 1.0 / ((mass * mass - s) - 1j * mass * width)


def bw_relativity(np, s, mass, width):
    """相对论修正 BW（分子带 $k$ 因子，与 `BW_relativity` 逐式相同）。"""
    gamma = np.sqrt(mass * mass * (mass * mass + width * width))
    k = np.sqrt(2 * np.sqrt(2) * mass * np.abs(width) * gamma
                / np.pi / np.sqrt(mass * mass + gamma))
    return k / ((mass * mass - s) - 1j * mass * width)


def flatte980(np, s, mass, g_pipi, rg):
    r"""$f_0(980)$ 耦合道 Flatté（$\pi\pi$ + $K\bar K$）。

    `kk_dis` 里 `g_kk = rg * g_pipi`，这里照抄 —— 所以自由参数是
    `(mass, g_pipi, rg)` 三个，不是四个。
    """
    g_kk = rg * g_pipi
    rho_kk = np.sqrt(np.abs(1 - 4 * M_K * M_K / s))
    rho_pipi = np.sqrt(np.abs(1 - 4 * M_PI * M_PI / s))
    return 1.0 / ((mass * mass - s) - 1j * (g_pipi * rho_pipi + g_kk * rho_kk))


def flatte1270(np, s, mass, width):
    """$f_2(1270)$ 的 Flatté 形式（`flatte1270` 逐式）。"""
    rm = mass * mass
    gr = mass * width
    q2r = 0.25 * rm - 0.0194792
    b2r = q2r * (q2r + 0.1825) + 0.033306
    g11270 = gr * b2r / np.power(q2r, 2.5)
    q2 = 0.25 * s - 0.0194792
    b2 = q2 * (q2 + 0.1825) + 0.033306
    g1 = g11270 * np.power(q2, 2.5) / b2
    return gr / ((s - rm) + 1j * g1)


def flatte500(np, s, mass, b1, b2, b3, b4, b5):
    r"""$f_0(500)/\sigma$ 的 Flatté 形式（`flatte500` 逐式）。"""
    m2 = mass * mass
    rp = M_PI_500
    cro1 = np.sqrt(np.abs((s - (2 * rp) ** 2) * s)) / s
    cro2 = np.sqrt(np.abs((m2 - (2 * rp) ** 2) * m2)) / m2
    pip1 = np.sqrt(np.abs(1.0 - 0.3116765584 / s)) / (1.0 + np.exp(9.8 - 3.5 * s))
    pip2 = (np.sqrt(np.abs(1.0 - 0.3116765584 / m2))
            / (1.0 + np.exp(9.8 - 3.5 * m2)))
    cgam1 = (mass * (b1 + b2 * s) * (s - MPI2D2) / (m2 - MPI2D2)
             * np.exp(-(s - m2) / b3) * cro1 / cro2)
    cgam2 = mass * b4 * pip1 / pip2
    return 1.0 / ((m2 - s) - 1j * b5 * (cgam1 + cgam2))


def none(np, s):
    """恒等（= 1）。给"这一道不加线形"一个显式名字。"""
    del np
    return 1.0 + 0.0 * s


# --------------------------------------------------------------- tf-pwa 口径
# 下面三个线形逐式复刻 tf-pwa（`amp/breit_wigner.py` 的 BWR2 + Gamma2、
# `amp/flatte.py` 的 Flatte），对应耦合道自由半径与双极点形式：
# —— 那份已经与 tf-pwa 逐块对拍到 1e-14（`RESULTS_fit.md` §1.1、§4.2）。
#
# 它们需要**不进拟合向量的常数**（分波 l、半径 d、子粒子质量），这些叫
# "静态参数"，见 `STATIC_PARAMS`：写在 `resonances_config.toml` 里，由
# `evaluate(..., static=...)` 以关键字传入。
_BPRIME = {0: (1.0,), 1: (1.0, 1.0), 2: (1.0, 3.0, 9.0),
           3: (1.0, 6.0, 45.0, 225.0),
           4: (1.0, 10.0, 135.0, 1575.0, 11025.0),
           5: (1.0, 15.0, 315.0, 6300.0, 99225.0, 893025.0)}


def bprime_poly(l, z):
    """tf-pwa `breit_wigner.py:332` 的 Blatt-Weisskopf 多项式（最高次在前，Horner）。"""
    out = 0.0 * z
    for c in _BPRIME[int(l)]:
        out = out * z + c
    return out


def q2_two_body(np, s, ma, mb):
    """两体 breakup 动量平方 `(s-(ma+mb)²)(s-(ma-mb)²)/(4s)`，负值截到 0。"""
    return np.maximum((s - (ma + mb) ** 2) * (s - (ma - mb) ** 2) / (4.0 * s), 0.0)


def _bwr_core(np, s, mass, width, q2s, q02, l, d):
    r"""$1/(m_0^2 - s - i m_0 \Gamma(s))$，
    $\Gamma = \Gamma_0 (q^2/q_0^2)^{l+1/2} (m_0/\sqrt s) B'_l(q_0^2d^2)/B'_l(q^2d^2)$。"""
    bp = bprime_poly(l, q02 * d * d) / bprime_poly(l, q2s * d * d)
    r = q2s / q02
    gam = width * r ** l * np.sqrt(r) * (mass / np.sqrt(s)) * bp
    return 1.0 / ((mass * mass - s) - 1j * mass * gam)


def bwr_tf(np, s, mass, width, *, l, d, m1, m2):
    """tf-pwa 的 `BWR`（跑动宽度），两个子粒子质量都是常数 `m1, m2`。

    `q²` 与 `q0²` 用同一对质量算：`q² = q(s; m1, m2)`，`q0² = q(m0²; m1, m2)`。
    此处 f → ππ 子粒子按物理带电/Kaon 阈值口径取值 0.493677。
    """
    q2s = q2_two_body(np, s, m1, m2)
    q02 = q2_two_body(np, mass * mass, m1, m2)
    return _bwr_core(np, s, mass, width, q2s, q02, l, d)


def bwr_tf_s2(np, s, s2, mass, width, *, l, d, m1_ref, m2):
    r"""tf-pwa 的 `BWR`，第一个子粒子是**中间态**：`|q|²` 用它的**逐事例**质量。

    `s2` 是那个子粒子自己的不变质量平方（K* → φπ 里是 $s_\phi = m^2(K^+K^-)$）：

        q²  = q(s;  √s2,   m2)       逐事例（tf-pwa `cal_angle` 用数据算子粒子质量）
        q0² = q(m0²; m1_ref, m2)     常数（配置里的 φ 质量）

    注：K* 宽度里若改用常数 m_φ 替代逐事例 s2，会留下约 1e-3 的残差。
    """
    q2s = q2_two_body(np, s, np.sqrt(s2), m2)
    q02 = q2_two_body(np, mass * mass, m1_ref, m2)
    return _bwr_core(np, s, mass, width, q2s, q02, l, d)


def flatte_tf(np, s, mass, g_pipi, g_kk, *, m_pi, m_k):
    r"""tf-pwa 的 `Flatte`（`amp/flatte.py:10`），**不是** `flatte980`：

    $$R = 1 / (m_0^2 - s - i\,m_0 (g_{\pi\pi}\rho_{\pi\pi} + g_{KK}\rho_{KK})),\quad
      \rho = q/\sqrt s$$

    阈值以下 `q` 解析延拓成 `i·sqrt(|p²|)/(2√s)`，所以 KK 道在 `s < 4m_K²` 时
    贡献实部。`g_pipi`/`g_kk` 是 tf-pwa 的 `g_0`/`g_1`。
    """
    m = np.sqrt(s)

    def q(ma, mb):
        p2 = (s - (ma + mb) ** 2) * (s - (ma - mb) ** 2)
        above = np.sqrt(np.maximum(p2, 0.0)) / (2.0 * m)
        below = np.sqrt(np.maximum(-p2, 0.0)) / (2.0 * m)
        return above + 1j * below

    rho = (g_pipi * q(m_pi, m_pi) + g_kk * q(m_k, m_k)) / m
    return 1.0 / ((mass * mass - s) + 1j * mass * rho)


#: 传播子种类 -> (函数, 需要的参数名, 一句话说明)
PROPAGATORS = {
    "none": (none, (), "恒等 1（不加线形因子）"),
    "BW": (bw, ("mass", "width"), "非相对论 Breit-Wigner"),
    "BW_relativity": (bw_relativity, ("mass", "width"),
                      "相对论修正 BW（分子带 k 因子）"),
    "flatte980": (flatte980, ("mass", "g_pipi", "rg"),
                  "f0(980) 耦合道 Flatté（ππ+KK̄，g_kk = rg·g_pipi）"),
    "flatte1270": (flatte1270, ("mass", "width"), "f2(1270) Flatté 形式"),
    "flatte500": (flatte500, ("mass", "b1", "b2", "b3", "b4", "b5"),
                  "f0(500)/σ Flatté 形式（5 个线形参数）"),
    "BWR_tf": (bwr_tf, ("mass", "width"),
               "tf-pwa BWR（跑动宽度，Blatt-Weisskopf 半径 d，子粒子质量常数）"),
    "BWR_tf_s2": (bwr_tf_s2, ("mass", "width"),
                  "tf-pwa BWR，第一个子粒子的质量逐事例取 √s2（K*→φπ）"),
    "flatte_tf": (flatte_tf, ("mass", "g_pipi", "g_kk"),
                  "tf-pwa Flatte（ππ + KK̄，阈值下解析延拓）"),
}

#: 不进拟合向量的**静态参数**（分波、半径、子粒子质量）。写在
#: `resonances_config.toml` 的 `static = {...}` 里，以关键字传给公式。
#: 不在表里的种类没有静态参数。
STATIC_PARAMS = {
    "BWR_tf": ("l", "d", "m1", "m2"),
    "BWR_tf_s2": ("l", "d", "m1_ref", "m2"),
    "flatte_tf": ("m_pi", "m_k"),
}

#: 需要**第二个**逐事例不变量 `s2` 的种类（`s2 = "<节点名>"`）。
NEEDS_S2 = ("BWR_tf_s2",)

#: 线形参数（非质量/宽度）。README 的分类统计与默认先验宽度用它。
SHAPE_PARAMS = ("g_pipi", "rg", "b1", "b2", "b3", "b4", "b5")

#: 每个参数的**物理**开区间 `(lo, hi)`，供优化器做 box 约束（`None` = 该侧放开）。
#:
#: 为什么必须有：传播子参数一旦进入无约束的 L-BFGS-B，就会跑到荒谬的
#: 地方去 —— 实测 `psi_kkpi0` 短跑 80 步，$m_{K^*}\to-2078$、
#: $m_{K^*(2380)}\to22960$，而似然照样下降。原因是 BW 的 $|f|$ 只依赖
#: $m^2$ 与 $m\Gamma$ 的组合，远处也有"看起来更好"的假极小。
#:
#: 数值取自 `kk_dis/resonances_config.toml` 的 `range`（那里是
#: `[lo, hi]`，中心是初值），保守地放成 ±60%，保证初值在内部。
PARAM_RANGES = {
    "mass": (0.20, 4.00),      # GeV；下界避开 ππ 阈值以下的非物理区
    "width": (0.0, 1.50),      # GeV；宽度必须非负
    "g_pipi": (0.0, 2.0),      # flatte980 / flatte_tf 的 ππ 耦合
    "g_kk": (0.0, 2.0),        # flatte_tf 的 KK̄ 耦合
    "rg": (0.01, 60.0),        # g_KK/g_pipi 比值
    "b1": (-10.0, 10.0),
    "b2": (-10.0, 10.0),
    "b3": (0.01, 10.0),        # 出现在 exp(-(s-m²)/b3) 的分母上，不能为 0
    "b4": (-10.0, 10.0),
    "b5": (-10.0, 10.0),
}


def bounds(kind, name):
    """参数 `name` 在 `kind` 传播子里的 `(lo, hi)`；没定义就返回 `(None, None)`。"""
    return PARAM_RANGES.get(name, (None, None))


def required(kind):
    """该传播子种类需要哪些参数（顺序固定，决定 `free_params.toml` 的行序）。"""
    if kind not in PROPAGATORS:
        raise KeyError("未知传播子 %r（可用：%s）"
                       % (kind, ", ".join(sorted(PROPAGATORS))))
    return PROPAGATORS[kind][1]


def describe(kind):
    if kind not in PROPAGATORS:
        raise KeyError("未知传播子 %r（可用：%s）"
                       % (kind, ", ".join(sorted(PROPAGATORS))))
    return PROPAGATORS[kind][2]


def static_required(kind):
    """该种类需要哪些静态参数（不进拟合向量）。"""
    required(kind)
    return STATIC_PARAMS.get(kind, ())


def needs_s2(kind):
    return kind in NEEDS_S2


def evaluate(kind, params, s, np, static=None, s2=None):
    """按 `kind` 求值，返回 complex `(N,)`。

    `params` 是 `{参数名: 标量}`（jax 或 numpy 标量/追踪值），`s` 是 `(N,)`，
    `np` 是 `jax.numpy` 或 `numpy` —— **由调用方显式给**，不在里面猜：
    拟合侧要 jax 才能求导，`verify_math.py` 要 numpy 才能"独立重算"。

    `static` 是 `STATIC_PARAMS[kind]` 列出的常数；`s2` 只给 `NEEDS_S2` 的种类。
    """
    if kind not in PROPAGATORS:
        raise KeyError("未知传播子 %r（可用：%s）"
                       % (kind, ", ".join(sorted(PROPAGATORS))))
    fn, names, _ = PROPAGATORS[kind]
    kw = {}
    for nm in STATIC_PARAMS.get(kind, ()):
        if not static or nm not in static:
            raise KeyError("传播子 %s 缺静态参数 %r" % (kind, nm))
        kw[nm] = static[nm]
    args = [params[n] for n in names]
    if kind in NEEDS_S2:
        if s2 is None:
            raise KeyError("传播子 %s 需要 s2" % kind)
        return fn(np, s, s2, *args, **kw)
    return fn(np, s, *args, **kw)
