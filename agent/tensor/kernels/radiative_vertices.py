#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""辐射衰变 $\psi\to\gamma X$ 的**顶点按 $J^{PC}$ 分类**，返回 $U^{\mu\nu}$。

## 为什么需要这一层

`radiative.py` 原来只有两种顶点：
`U_f0`（$0^{-+}$ 的 $g^{\mu\nu}$ 特例）与 `U_fJ_set`（$\gamma f_J$）。
但论文 896–1384 行的例 8–11 是 $\psi\to\gamma X$，$X$ 的
$J^{PC}\in\{0^{-+},0^{++},1^{++},1^{-+},2^{++},2^{-+},3^{++},3^{-+}\}$，
每个 $J^{PC}$ 有**自己的一组** $U^i_{\mu\nu}$。这一层就是把"顶点"从
"具体衰变道"里抽出来。

## 因子化

$$U^{\mu\nu}=V^{\mu\nu}\bigl[\text{子链张量}\bigr]$$

* **顶点层**（本模块）：只依赖 $\psi$ 动量、光子动量 $q$、
  $X$ 的动量 $K=p_\psi-q$、以及子链给出的张量 $T$（秩 1 或 2）；
* **子链层**（各 `chains/` 目录）：给出 $T$，即 $X\to yz$、$y\to\pi\pi$ 等。

这样例 8–11 只要各自给出 $T$，顶点复用同一套。

## 独立振幅数 —— 本模块的**主判据**

光子只有 $\lambda_\gamma=\pm1$，所以 $\psi\to\gamma X$ 的独立螺旋度振幅数是

$$\#= \texttt{radiative\_rank}(J_X)=\begin{cases}1 & J=0\\ 2 & J=1\\ 3 & J\ge2\end{cases}$$

每个 $J^{PC}$ 家族给出的张量个数**必须**等于它，且秩也必须是它 ——
这是 `tests/test_radiative_vertices.py` 的第一条测试。

## 规范不变性 —— 第二条主判据

光子的 $U^{\mu\nu}$ 必须满足

$$q_\nu U^{\mu\nu}=0$$

（否则 $\varepsilon_\gamma^\nu U_{\mu\nu}$ 里会混进纵向光子态，
物理光子只有两个横向态）。**每个家族的每一支都要过这一条。**

⚠️ 这不是自动成立的：论文里含**自由** $q^\mu$ 的项（如
$q_\mu X_{\nu\alpha}p_\psi^\alpha$）本身不破坏它，但含 $q^\nu$ 位置的项会。
测试对每一支单独检查。
"""
from __future__ import annotations

import os
import sys

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:                        # 包内（正常路径）
    from . import _backend as _B
    from . import covariant as _C
    from . import radiative as _R
except ImportError:         # 被 emitter 拷贝成产物目录里的顶层模块后
    import _backend as _B
    import covariant as _C
    import radiative as _R

xp = _B.xp


def _atleast2(v):
    v = xp.asarray(v)
    return v.reshape((1, -1)) if v.ndim == 1 else v


def _n(v):
    return _atleast2(v).shape[0]


def X_momentum(psi, q):
    r"""$K=p_\psi-q$ = 中间态 $X$ 的四动量，`(N,4)`。"""
    psi, q = _atleast2(psi), _atleast2(q)
    return psi - q


def _bl(order, psi, q, K, n=None):
    """位垒因子 $B_l$，返回 `(N,)`。`order=None` 时返回全 1。"""
    if order is None:
        return xp.ones(_n(psi) if n is None else n)
    return xp.asarray(_C._BL[int(order)](psi, q, K), dtype=float)


# =====================================================================
# 0^{-+}（赝标）：唯一耦合 ε_{μναβ}ψ^μ e^ν q^α p_ψ^β ⇒ U = S_{μν}
# =====================================================================
def vertex_0m(X, psi, q, Bl=None, Bl_pair=None):
    r"""$\psi\to\gamma 0^{-+}$：**1** 支，`(N,1,4,4)`。

    论文 906–912 行：每一支都是 $S_{\mu\nu}B_1f$，
    区别只在 $f$ 是哪个子链的标量。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    S = _R.S_munu(psi, q)
    b = _bl(1, psi, q, X_momentum(psi, q)) if Bl is None else xp.asarray(Bl)
    Xf = xp.asarray(X)
    Xf = Xf.reshape(Xf.shape[0]) if Xf.ndim > 1 else Xf
    return xp.stack([S * (Xf * b)[:, None, None]], axis=1)


# =====================================================================
# 0^{++}（标量）：唯一耦合 g_{μν}
# =====================================================================
def vertex_0p(X, psi, q, Bl=None, Bl_pair=None):
    r"""$\psi\to\gamma 0^{++}$：**1** 支，`(N,1,4,4)`，$U=g_{\mu\nu}f$。

    论文 1150 行 $<\gamma 0^{++}|\sigma\sigma>=g_{\mu\nu}[...]$。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    G = xp.asarray(_C.metric(), dtype=float)
    Xf = xp.asarray(X)
    Xf = Xf.reshape(Xf.shape[0]) if Xf.ndim > 1 else Xf
    u = xp.ones_like(Xf) if Bl is None else xp.asarray(Bl)
    return xp.stack([G[None, :, :] * (Xf * u)[:, None, None]], axis=1)


# =====================================================================
# 1^{++}（轴矢）：2 支
# =====================================================================
def vertex_1p(X, psi, q, Bl=None, Bl_pair=(1, 2)):
    r"""$\psi\to\gamma 1^{++}$：**2** 支，`(N,2,4,4)`。

    论文 937–947 行：

        U_1 = ε_{μναβ}p_ψ^α t̃^{(1)β} f
        U_2 = q_μ S_{νβ} t̃^{(1)β} B_2 f

    `t1` 是子链的秩 1 张量 `(N,4)`；`Xf` 是标量耦合 `(N,)`。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    K = X_momentum(psi, q)
    X = xp.asarray(X)
    t1 = X.reshape(X.shape[0], 4) if X.ndim > 2 else X
    Xf = xp.ones(t1.shape[0], dtype=t1.dtype)
    eps = xp.asarray(_C.leci_four(), dtype=float)
    S = _R.S_munu(psi, q)
    b1 = _bl(Bl_pair[0], psi, q, K)
    b2 = _bl(Bl_pair[1], psi, q, K)

    scal = t1 * Xf[:, None]                        # t̃^(1)β f  -> (N,4)
    # U_1 = ε_{μναβ} p_ψ^α (t̃^(1)β f)   —— 只有 **一个** 动量 p_ψ
    # ⚠️ 不要在这里放 q：tex 949 行是 ε_{μναβ}p_ψ^α t̃^{(1)β}，
    #    ε 的第 3 槽给 p_ψ、第 4 槽给 t̃。（曾经误写成 p 与 q 同时出现。）
    u1 = xp.einsum("mnls,el,es->emn", eps, psi, scal) * b1[:, None, None]
    # U_2 = q_μ S_{νβ} t̃^(1)β f B_2
    u2 = xp.einsum("em,en->emn", q, xp.einsum("emn,en->em", S, scal))
    u2 = u2 * b2[:, None, None]
    return xp.stack([u1, u2], axis=1)


# =====================================================================
# 1^{-+}（奇异）：2 支
# =====================================================================
def vertex_1m(X, psi, q, Bl=None, Bl_pair=None):
    r"""$\psi\to\gamma 1^{-+}$：**2** 支，`(N,2,4,4)`。

    论文 983–1003 行：

        U_1 = g_{μν} S_{γδ} T^{γδ} B_1
        U_2 = q_μ ε_{νβγδ} K^β T^{γδ} B_1

    `T2` 是子链的秩 2 张量 `(N,4,4)`。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    K = X_momentum(psi, q)
    T2 = xp.asarray(X)
    S = _R.S_munu(psi, q)
    eps = xp.asarray(_C.leci_four(), dtype=float)
    G = xp.asarray(_C.metric(), dtype=float)
    b = _bl(1, psi, q, K) if Bl is None else xp.asarray(Bl, dtype=float)

    # S_{γδ}T^{γδ}
    st = xp.einsum("ecd,ecd->e", S, T2)
    u1 = G[None, :, :] * (st * b)[:, None, None]
    # ε_{νβγδ} K^β T^{γδ}  -> 先缩 K 与 T，剩 ν
    inner = xp.einsum("nbsd,es,esd->en", eps, K, T2)          # (N,4)
    u2 = xp.einsum("em,en->emn", q, inner) * b[:, None, None]
    return xp.stack([u1, u2], axis=1)


# =====================================================================
# 2^{++}（张量）：3 支
# =====================================================================
def vertex_2p(X, psi, q, Bl=None, Bl_pair=(2, 2)):
    r"""$\psi\to\gamma 2^{++}$：**3** 支，`(N,3,4,4)`。

    论文 1005–1030 行（$X$ 为 $2^{++}$，$T2$ 是子链秩 2 张量）：

        U_1 = P^{(2)}_{μναλ}(K) X^{αλ}
        U_2 = g_{μν} p_ψ^α p_ψ^β P^{(2)}_{αβγδ}(K) X^{γδ} B_2
        U_3 = q_μ p_ψ^λ P^{(2)}_{νλαβ}(K) X^{αβ} B_2

    这是 `U_fJ_set(J=2)` 的**推广**：那里 $X$ 是单个 $\tilde t^{(2)}$，
    这里允许任意秩 2 子链张量（含 $ε$ 收缩的那类）。
    """
    psi, q = _atleast2(psi), _atleast2(q)
    K = X_momentum(psi, q)
    T2 = xp.asarray(X)
    G = xp.asarray(_C.metric(), dtype=float)
    b1 = _bl(Bl_pair[0], psi, q, K)
    b2 = _bl(Bl_pair[1], psi, q, K)

    # U_1 = X_{μν}（裸张量；子链的 X 已含 P^{(2)}）
    u1 = T2 * b1[:, None, None]
    # U_2 = g_{μν} p_ψ^α p_ψ^β X_{αβ} B_2
    scal = xp.einsum("ea,eb,eab->e", psi, psi, T2)
    u2 = G[None, :, :] * (scal * b2)[:, None, None]
    # U_3 = q_μ X_{να} p_ψ^α B_2
    xa = xp.einsum("ena,ea->en", T2, psi)                      # (N,4)
    u3 = xp.einsum("em,en->emn", q, xa) * b2[:, None, None]
    return xp.stack([u1, u2, u3], axis=1)


# =====================================================================
# 2^{-+}：3 支
# =====================================================================
def vertex_2m(X, psi, q, Bl=None, Bl_pair=(1, 3)):
    r"""$\psi\to\gamma 2^{-+}$：**3** 支，`(N,3,4,4)`。

    论文 1063–1100 行（$X$ 为 $2^{-+}$，$T2$ 是子链秩 2 张量）：

        U_1 = ε_{μναβ}p_ψ^α T^{βγ} q_γ B_1
        U_2 = S_{μν} p_{ψγ} p_{ψδ} T^{γδ} B_3
        U_3 = q_μ S_{νγ} T^{γδ} p_{ψδ} B_3
    """
    psi, q = _atleast2(psi), _atleast2(q)
    K = X_momentum(psi, q)
    T2 = xp.asarray(X)
    eps = xp.asarray(_C.leci_four(), dtype=float)
    S = _R.S_munu(psi, q)
    b1 = _bl(Bl_pair[0], psi, q, K)
    b3 = _bl(Bl_pair[1], psi, q, K)

    # T^{βγ} q_γ
    Tq = xp.einsum("ebg,eg->eb", T2, q)                       # (N,4)
    # U_1 = ε_{μναβ} p_ψ^α (T^{βγ} q_γ)   —— q 已缩进 Tq，不要再缩一次
    u1 = xp.einsum("mnls,el,es->emn", eps, psi, Tq) * b1[:, None, None]
    # p_{ψγ}p_{ψδ}T^{γδ}
    pt = xp.einsum("es,ed,esd->e", psi, psi, T2)
    u2 = xp.einsum("emn,e->emn", S, pt * b3)
    # S_{νγ} T^{γδ} p_{ψδ}
    Sp = xp.einsum("eng,egd,ed->en", S, T2, psi)              # (N,4)
    u3 = xp.einsum("em,en->emn", q, Sp) * b3[:, None, None]
    return xp.stack([u1, u2, u3], axis=1)


# =====================================================================
# 分派
# =====================================================================
#: $J^{PC}$ -> (构造函数, 独立振幅数, 期望的螺旋度秩)
FAMILIES = {
    "0-+": (vertex_0m, 1, 1),
    "0++": (vertex_0p, 1, 1),
    "1++": (vertex_1p, 2, 2),
    "1-+": (vertex_1m, 2, 2),
    "2++": (vertex_2p, 3, 3),
    "2-+": (vertex_2m, 3, 3),
}


def count(jpc):
    """该 $J^{PC}$ 家族的支数（应等于 `radiative_rank(J)`）。"""
    return FAMILIES[jpc][1]


def build(jpc, X, psi, q, **kw):
    r"""按 $J^{PC}$ 造 $U$ 栈，返回 `(N,n,4,4)`。

    `X` 是子链张量，本模块**不检查**它的形状 —— 各家族自己按下标缩并，
    形状不对会在 einsum 处报错，这比静默 broadcast 安全。

    | $J^{PC}$ | 需要的 $X$ |
    |---|---|
    | $0^{-+}$ / $0^{++}$ | 标量 `(N,)` |
    | $1^{++}$ | 秩 1 `(N,4)` |
    | $1^{-+}$ / $2^{++}$ / $2^{-+}$ | 秩 2 `(N,4,4)` |

    `**kw` 透传位垒参数（`Bl=` 或 `Bl_pair=`）。
    """
    fn = FAMILIES[jpc][0]
    return fn(X, psi, q, **kw)


def __repr__():                                              # pragma: no cover
    return "radiative_vertices(jpc=%s)" % ", ".join(sorted(FAMILIES))
