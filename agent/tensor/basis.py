#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""表象层（basis layer）—— 4 个表象钩子的注册表。

框架把"预计算什么、拟合时怎么用"这件事抽成四个钩子，每条路线只是这四件事的
一组选择：

    CACHE_BASIS      生成器写进 cache 的是哪个表象
                     "cartesian"（实数 T_i(e,mu)） | "helicity"（复数 W_i(e,lambda)）
                     | "omega"（与 (l,s) 无关的角向对象）
    ROTATE_AT_FIT    拟合时是否再做一次 EPS_A 旋转
    HELICITY_LAYER   强度是否只取 lambda = +-1
    N_COMPONENTS     cache 里存几个洛伦兹分量（2 -> (x,y)，3 -> (x,y,z)）
    precompute(T)    生成器要用的一步
    amplitude(blk)   拟合时对"耦合 x 传播子缩并完"的振幅块做的事
    intensity(blk)   强度
    env()            跑 run/ 里的共享 likelihood 时要设的环境变量

本模块是**表象层的规范定义**：`analyses/*/run/base_functions.py` 里那 255 行
表象层（`EPS_A` / `apply_helicity` / `intensity_from_amplitude` /
`_assemble_omega_cache` …）目前不在任何模板里，任何一次全量重跑生成器都会让
`likelihood_function.py` ImportError。框架提供这一层的模板，由分析内 agent 实例化。

四条路线（`4_三条路线/method{1..4}/basis.py`）逐条对应下面的注册项，数值已用
四路线拟合基准交叉验证（`four_route_fit_bench.md`）。
"""
from __future__ import annotations

import numpy as onp

from .kernels import _backend as _B
from .kernels import helicity as _hel

__all__ = ["BASES", "get", "names", "env_for", "describe_all", "check_consistency"]


class Basis:
    """一个表象的四个钩子 + 元数据。"""

    def __init__(self, name, title, cache_basis, rotate_at_fit, helicity_layer,
                 n_components, precompute, amplitude, intensity, env, describe,
                 tensor_rank=None):
        self.name = name
        self.title = title
        self.cache_basis = cache_basis
        self.rotate_at_fit = rotate_at_fit
        self.helicity_layer = helicity_layer
        self.n_components = n_components
        # 二阶张量支持（辐射衰变）：`n_components` 可以是元组，如 (3,3)。
        # 开放外线自旋支持：`n_components=None`（具体轴由 .npy.json 元数据描述）。
        # 未显式给 `tensor_rank` 时按 `n_components` 的形状推断，
        # 所以**现有全部表象仍然是 rank 1**，行为零变化。
        if n_components is None:
            self.tensor_rank = 0 if tensor_rank is None else int(tensor_rank)
            self.component_axes = ()
        else:
            if tensor_rank is None:
                tensor_rank = len(n_components) if isinstance(n_components, tuple) else 1
            self.tensor_rank = int(tensor_rank)
            if self.tensor_rank == 1:
                if isinstance(n_components, tuple) and len(n_components) != 1:
                    raise ValueError("%s: n_components=%r 与 tensor_rank=1 不符"
                                     % (name, n_components))
                self.component_axes = (int(n_components) if not isinstance(
                    n_components, tuple) else int(n_components[0]),)
            else:
                if not isinstance(n_components, tuple) or \
                        len(n_components) != self.tensor_rank:
                    raise ValueError(
                        "%s: tensor_rank=%d 需要 n_components 是长度 %d 的元组，得到 %r"
                        % (name, self.tensor_rank, self.tensor_rank, n_components))
                self.component_axes = tuple(int(x) for x in n_components)
        self._precompute = precompute
        self._amplitude = amplitude
        self._intensity = intensity
        self._env = env
        self._describe = describe

    def precompute(self, T):
        return self._precompute(T)

    def amplitude(self, contracted):
        return self._amplitude(contracted)

    def intensity(self, amplitude_block):
        return self._intensity(amplitude_block)

    def env(self):
        return dict(self._env())

    def describe(self):
        return self._describe()

    def __repr__(self):
        if self.n_components is None:
            k = "open"
        elif self.tensor_rank == 1:
            k = "%d" % self.n_components
        else:
            k = "x".join(str(x) for x in self.component_axes)
        return "<Basis %s cache=%s rotate=%s hel=%s k=%s rank=%d>" % (
            self.name, self.cache_basis, self.rotate_at_fit,
            self.helicity_layer, k, self.tensor_rank)


    def contract(self, U, eps_rows, photon):
        """二阶张量表象的缩并钩子；一阶表象用不到。

        `U`      : `(..., a, b)`           —— 该表象的原始张量
        `eps_rows` : `(na, a)`             —— 第一个指标的基
        `photon`   : `(nb, b)`             —— 第二个指标的基

        返回 `(..., na, nb)`。默认实现是两侧各缩一个指标；特殊表象可覆盖。
        """
        xp = _B.xp
        return xp.einsum("...ab,ia,jb->...ij", U, eps_rows, photon)


# ------------------------------------------------- 辐射（秩 2）的强度钩子
def _rad_hel_intensity(blk):
    """辐射螺旋度强度：沿**两个**末轴非相干求和。

    `blk` 的 dplex 布局是 `(2, ..., 2, 2)`：轴 0 = (Re, Im)，
    末两轴 = (lam_psi, lam_gamma)。与非辐射的区别只是求和轴从 1 个变 2 个。
    """
    abs2 = blk[0] ** 2 + blk[1] ** 2          # (..., 2, 2)
    return abs2.sum(axis=(-2, -1))


def _rad_cov_intensity(blk):
    """辐射协变强度 —— **必须先缩并，不能直接求和**。

    `blk` 的布局是 `(2, ..., 3, 3)`：轴 0 = (Re, Im)，
    末两轴 = $(\\mu,\\nu)$，两者都是**自由**指标。

    ⚠️ 直接 `sum over (mu,nu)` 是**错的**：那是把 $\\psi$ 与光子的
    洛伦兹分量当成观测量（实测 708.1 vs 正确 507.5，差 40%）。
    正确算法是

        I(e,l_psi) = sum_{l_gamma} | sum_k g_k eps_A[l_psi,mu]
                                      U_k[mu,nu] photon_pol[e,l_gamma,nu] |^2

    它需要**逐事例**的 `photon_pol` 与 `eps_A`，这两样不在 cache 里。
    所以本钩子在拿到未缩并的张量时**显式报错**，而不是给一个看起来
    合理、实际错的数（静默错误是最难发现的一类）。

    下游接入时应该：拟合侧先做缩并（把 `photon_pol` 与 `eps_A` 作用掉），
    再把缩并后的 `(2, ..., 2, 2)` 交给 `_rad_hel_intensity` ——
    也就是说 `radiative_covariant` 最终会走和 `radiative_cascade`
    **同一条**强度路径。见 `test_radiative_a1.py` 的 `_gram`。
    """
    raise NotImplementedError(
        "radiative_covariant 的强度不能直接对 (mu,nu) 求和 —— 两个指标都是"
        "自由的。请先在拟合侧用 eps_A 与 photon_pol 缩并，再按 "
        "radiative_cascade 的两轴求和算强度。"
        "（直接求和实测差 40%，见 basis.py 的 _rad_cov_intensity 说明。）")


# --------------------------------------------------------------- 路线 1
def _cartesian_precompute(T):
    """笛卡尔表象就是张量本身。

    走 `_B.xp` 而不是 host numpy：拟合侧会在 jit 里调用这个钩子，传进来的是
    tracer，`onp.asarray` 会直接抛 TracerArrayConversionError。
    """
    return _B.xp.asarray(T, dtype=_B.xp.float64)[..., :3]


def _identity(contracted):
    return contracted


def _cartesian_intensity(blk):
    """I = |A_x|^2 + |A_y|^2。dplex 布局 (2, ..., k)，轴 0 = (Re, Im)。"""
    abs2 = blk[0] ** 2 + blk[1] ** 2
    return abs2[..., _hel.CARTESIAN_TRANSVERSE].sum(axis=-1)


# --------------------------------------------------------------- 路线 2
def _rot_amplitude(contracted):
    """把 dplex 布局 (2,...,k) 的笛卡尔块旋到 (2,...,3)。"""
    return _hel.amplitude(contracted)


def _hel_intensity(blk):
    return _hel.intensity(blk)


def _open_spin_precompute(T):
    return _B.xp.asarray(T, dtype=_B.xp.complex128)


def _open_spin_intensity(blk):
    """开放外线自旋强度：对全部外线自旋轴非相干求模方和。

    dplex 布局 `(2, N, *spin_axes)`（轴 0 = Re/Im，轴 1 = event）。
    """
    abs2 = blk[0] ** 2 + blk[1] ** 2
    if abs2.ndim <= 1:
        return abs2
    return abs2.sum(axis=tuple(range(1, abs2.ndim)))


def _env(cache_basis, hel):
    return {"TENSOR_BASIS": cache_basis, "HELICITY_LAYER": "1" if hel else "0"}


BASES = {
    "cartesian": Basis(
        name="cartesian",
        title="协变张量（笛卡尔表象）",
        cache_basis="cartesian",
        rotate_at_fit=False,
        helicity_layer=False,
        n_components=3,
        precompute=_cartesian_precompute,
        amplitude=_identity,
        intensity=_cartesian_intensity,
        env=lambda: _env("cartesian", False),
        describe=lambda: (
            "预计算: T_i(e,mu) 实数 (x,y[,z])\n"
            "拟合  : I = |T_x|^2 + |T_y|^2\n"
            "注    : 螺旋度求和被吞掉了；lambda = 0 分量即使存了也不参与"),
    ),
    "cov_to_helicity": Basis(
        name="cov_to_helicity",
        title="协变张量 -> 拟合时旋到螺旋度表象",
        cache_basis="cartesian",     # 与 cartesian 逐位相同的 cache
        rotate_at_fit=True,
        helicity_layer=True,
        n_components=3,              # 要看到 lambda = 0 就必须存 z
        precompute=_cartesian_precompute,
        amplitude=_rot_amplitude,
        intensity=_hel_intensity,
        env=lambda: _env("cartesian", True),
        describe=lambda: (
            "预计算: T_i(e,mu) 实数 (x,y[,z])   <-- 与 cartesian 同一份文件\n"
            "拟合  : W = EPS_A . T，I = sum_{lambda=+-1} |W_lambda|^2\n"
            "代价  : 每次迭代多一次逐事例旋转"),
    ),
    "helicity": Basis(
        name="helicity",
        title="一开始就在螺旋度表象下计算",
        cache_basis="helicity",
        rotate_at_fit=False,
        helicity_layer=True,
        n_components=3,
        precompute=_hel.precompute,
        amplitude=_identity,
        intensity=_hel_intensity,
        env=lambda: _env("helicity", True),
        describe=lambda: (
            "预计算: W_i(e,lambda) = EPS_A . T_i，复数 (lambda=+1,0,-1)\n"
            "拟合  : I = sum_{lambda=+-1} |W_lambda|^2，不再有洛伦兹指标\n"
            "代价  : cache 变大，缩并从 2 个实 einsum 变 4 个"),
    ),
    "omega": Basis(
        name="omega",
        title="Omega 原生：预计算与道无关的角向对象，拟合时装配 H.D",
        cache_basis="omega",
        rotate_at_fit=False,
        helicity_layer=True,
        n_components=3,
        precompute=None,             # Omega 不走 T -> W 这条路
        amplitude=_identity,
        intensity=_hel_intensity,
        env=lambda: _env("omega", True),
        describe=lambda: (
            "预计算: Omega(e, lam_A, lam_phi, lam_f)  —— 与 (l,S) 无关\n"
            "拟合  : W_i = g_i * K_i(e) * (M_i . Omega)，即 tf-pwa 的 H.D\n"
            "代价  : cache 大 3 倍；循环里多一次 45 维缩并（不是为速度）"),
    ),
    "helicity_cascade": Basis(
        name="helicity_cascade",
        title="螺旋度级联：逐节点 H + 链级 einsum（任意深度、任意逐节点 (l,s)）",
        cache_basis="helicity",      # 落盘形状与 helicity **逐位同格式**
        rotate_at_fit=False,
        helicity_layer=True,
        n_components=3,
        precompute=None,             # 不走 T -> EPS_A 这条路
        amplitude=_identity,
        intensity=_hel_intensity,
        env=lambda: _env("helicity", True),
        describe=lambda: (
            "预计算: W_i(e,lambda) = A_chain[lam_A]，逐道直接算（不经过 EPS_A）\n"
            "拟合  : I = sum_{lambda=+-1} |W_lambda|^2  —— 与 helicity 完全相同\n"
            "能力  : 任意深度；每个节点可有多个 (l,s)（omega 的边界之外）\n"
            "代价  : cache 不再与 (l,s) 无关，每道一份（与 helicity 现状一致）"),
    ),
    # ---------------------------------------------------------- 辐射（秩 2）
    #
    # 辐射衰变 A = psi_mu e*_nu U^{mu nu} 有**两个**洛伦兹指标，一阶表象的
    # 单个末轴装不下。这两个表象把 tensor_rank 揭示为 2，`n_components`
    # 相应变成元组 —— 这是 `check_consistency` 之外唯一需要新增的机制。
    "radiative_covariant": Basis(
        name="radiative_covariant",
        title="辐射协变张量：U_k^{mu nu}（空间 3x3，实数）",
        cache_basis="radiative_cov",
        rotate_at_fit=True,          # 拟合时两侧各缩一个指标
        helicity_layer=False,
        n_components=(3, 3),
        precompute=None,             # 走 `_emit_radiative_covariant`
        amplitude=_identity,
        intensity=_rad_cov_intensity,
        env=lambda: _env("radiative_cov", False),
        describe=lambda: (
            "预计算: U_k(e,mu,nu) 实数 3x3（空间分量；时间分量恒不进强度）\n"
            "拟合  : W = eps_A . U . photon_pol，"
            "I = sum_{l_gamma} |sum_k g_k W|^2\n"
            "注    : 两个指标都是**自由**的，对 mu/nu 直接求和是错的"),
    ),
    "radiative_cascade": Basis(
        name="radiative_cascade",
        title="辐射螺旋度级联：W_k(e,lam_psi,lam_gamma)（2x2，复数）",
        cache_basis="radiative_hel",
        rotate_at_fit=False,
        helicity_layer=True,
        n_components=(2, 2),
        precompute=None,             # 走 `_emit_radiative_cascade`
        amplitude=_identity,
        intensity=_rad_hel_intensity,
        env=lambda: _env("radiative_hel", True),
        describe=lambda: (
            "预计算: W_k(e,lam_psi,lam_gamma) 复数 2x2，逐道直接算\n"
            "拟合  : I = sum_{lam_psi,lam_gamma} |W|^2 —— 沿**两个**轴求和\n"
            "注    : 与 radiative_covariant 由常数 5x3 矩阵 T 联系（A1）"),
    ),
    "open_spin": Basis(
        name="open_spin",
        title="开放外线自旋振幅：保留全部外线自旋轴（复数，由 .npy.json 描述）",
        cache_basis="open_spin",
        rotate_at_fit=False,
        helicity_layer=True,
        n_components=None,
        tensor_rank=0,
        precompute=_open_spin_precompute,
        amplitude=_identity,
        intensity=_open_spin_intensity,
        env=lambda: _env("open_spin", True),
        describe=lambda: (
            "预计算: A_i(e, *spin_axes) 复数，保留全部外线自旋轴，不截断、不缩并\n"
            "拟合  : 对全部外线自旋轴非相干求模方和，不假设母粒子 J=1 横向极化\n"
            "适用  : B 介子及一般母粒子、半整数自旋外线的手写/解析振幅缓存"),
    ),
}


def names():
    """全部表象名。"""
    return sorted(BASES)


def get(name):
    """按名取表象；未知则给出可用列表。"""
    if name not in BASES:
        raise KeyError("未知表象 %r；可用：%s" % (name, names()))
    return BASES[name]


def env_for(name):
    """跑 run/ 里的共享 likelihood 时要设的环境变量。"""
    return get(name).env()


def describe_all():
    """一页摘要，CLI `show` 用。"""
    out = []
    for n in names():
        b = BASES[n]
        out.append("### %s —— %s\n%s\n%s" % (n, b.title, b.describe(), repr(b)))
    return "\n\n".join(out)


def check_consistency(seed=7, n=6):
    """跨表象恒等式自检（最强回归）。

    `|W_{+1}|^2 + |W_{-1}|^2 == |T_x|^2 + |T_y|^2` 是**严格**等式，
    与 `4_三条路线/method3_helicity_native/gen_tensor.py` 的判据一致。
    """
    rng = onp.random.default_rng(seed)
    T = rng.normal(size=(n, 3))
    W = BASES["helicity"].precompute(T)
    lhs = onp.abs(W[:, 0]) ** 2 + onp.abs(W[:, 2]) ** 2
    rhs = T[:, 0] ** 2 + T[:, 1] ** 2
    d1 = float(onp.abs(lhs - rhs).max())

    # dplex 布局下的旋转：把 T 当成 (2, n, 3) 的 (Re, Im)，旋转后应逐位等于 W
    blk = onp.stack([T, onp.zeros_like(T)], axis=0)      # (2, n, 3)
    rot = BASES["cov_to_helicity"].amplitude(blk)      # (2, n, 3)
    d2 = float(onp.abs((rot[0] + 1j * rot[1]) - W).max())

    # 两条路线的强度必须逐位相同
    i1 = BASES["cartesian"].intensity(blk)
    i2 = BASES["cov_to_helicity"].intensity(rot)
    d3 = float(onp.abs(i1 - i2).max())
    return {"transverse_identity": d1, "rotate_matches_precompute": d2,
            "intensity_cartesian_vs_helicity": d3}
