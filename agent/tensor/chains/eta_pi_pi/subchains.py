#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""例 8：psi -> gamma eta pi+ pi- (tex 896-1101) 的子链张量。

## 拓扑

    psi2s  J=1
    +-- gamma   J=1  mass=0                末态
    +-- X       J^{PC} 可变                -> y + z
        +-- y    J=0 或 2                  -> 两个赝标量
        +-- z                              末态：eta 或 pi

三层。**顶点层**（radiative_vertices.py）管 psi->gamma X，
**本模块**管 X->yz 与 y->两赝标量，产出一个张量喂给顶点层：

    U^{mu nu}_{<gamma J^{PC}|(yz)i>} = V^{mu nu}_{J^{PC}}[ X^{(yz)}_i ]

两层**正交**：同一个 X^{(yz)} 可以喂不同 J^{PC} 的顶点；顶点层不认识 yz，
本模块不认识 J^{PC}。

## 记号（与 tex 对齐）

    q_(ij)           i,j 的相对动量 p_i - p_j      covariant.t_l(l, frame, pa, pb)
    t~^(l)_(ij)      q_(ij) 的秩-l 球张量，自带 B_l(Q_ij)    同上
    f_(ij)^(y)       耦合常数                      参数传入
    g~_X^{ab}        g^{ab} - K^a K^b / K^2        radiative_vertices.gt_perp

注意 y->两赝标量时 s=0（两个自旋 0 相加），所以 f0/a0 的波函数**没有**
额外张量因子 —— 它们对 X^{(yz)} 的贡献退化为一个标量耦合。只有
J_y>=2（f2、a2）才需要它的 t~^(2) 参与。

## 已知局限

* 只实现 J_y=0 与 J_y=2；J^{PC}=3^{+-} **未实现**（tex：2 GeV 以下 J<=2）；
* f_(ij) 全部作参数传入，本模块不给默认值 —— 它们在拟合里是自由的；
* X^{(yz)} 自带 B_l(Q_ij)；psi->gamma X 的 B_l(Q_psi gamma X) 由
  **顶点层**乘（调用方传 Bl= / Bl_pair=）。
"""
from __future__ import annotations

import os
import sys

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.tensor.kernels import covariant as _C                # noqa: E402
from agent.tensor.kernels import radiative_vertices as _V      # noqa: E402
from agent.tensor.kernels import _backend as _B                # noqa: E402

xp = _B.xp


def _a2(v):
    v = xp.asarray(v)
    return v.reshape((1, -1)) if v.ndim == 1 else v


def gt_perp(K):
    r"""g~_X^{ab} = g^{ab} - K^a K^b / K^2，`(N,4,4)`。

    tex 972 行。**对上标**的投影（$g$ 自逆）。这里自带一份，
    不去 import 顶点层的私有名 —— 两层只有 `build` 一个接口。
    """
    K = _a2(K)
    G = xp.asarray(_C.metric(), dtype=float)
    K2 = _C.dot(K, K)
    den = xp.where(xp.abs(K2) > 1e-300, K2, xp.ones_like(K2))
    return G[None, :, :] - xp.einsum("ei,ej->eij", K, K) / den[:, None, None]


def _couple(c, n):
    """把耦合常数统一成 (N,)（标量 -> 广播）。"""
    c = xp.asarray(c, dtype=float)
    return c if c.ndim else xp.full((n,), float(c))


# ===================================================================== 原型 S
def S_scalar(couple, n):
    r"""X->(yz) 只给一个标量耦合，`(N,)`。

    tex 1019/1021 行：<gamma 0^-+|(f0 eta)1> = S_mu nu B1 f_(12)^(f0)
    —— 标量介子没有张量因子，X^{(yz)} 就是**耦合常数本身**。
    """
    return _couple(couple, n)


def S_double_dot(tA, tB):
    r"""两个秩 2 张量的**全缩并**，`(N,)`。

    tex 1024 行：t~^(2)_(f2 eta) gd t~_(12)^(2) gd —— 一个标量。

    tA: X->f2 eta 的轨道张量（frame = K）
    tB: f2->pi pi 的自旋波函数（frame = p_f2）
    """
    return xp.einsum("eab,eab->e", xp.asarray(tA), xp.asarray(tB))


# ===================================================================== 原型 V
def V_orbital(l, frame, pa, pb, couple):
    r"""t~^(l)_(ab) f，返回 `(N,4)`（l=1）或 `(N,4,4)`（l=2）。

    X->yz 的轨道张量，相对动量 p_a - p_b，在 frame 系里无迹化。
    covariant.t_l **已含** B_l(Q_ab)，不要再乘一次。

    tex 949 行：1^++ 的 (f0 eta) 就是 t~^(1)b_(eta f0) f。
    """
    l = int(l)
    frame, pa, pb = _a2(frame), _a2(pa), _a2(pb)
    t = xp.asarray(_C.t_l(l, frame, pa, pb))
    c = _couple(couple, frame.shape[0])
    return t * c.reshape((c.shape[0],) + (1,) * l)


def V_gX_pair(K, t2_y, t1_yz, couple):
    r"""g~_X^{bg} t~^(2)_(12) gd  t~^(1)d_(yz) f，返回 `(N,4)`。

    tex 959 行（1^++ 的 (f2 eta) 第 1 支）。

    t2_y   : f2->pi pi 的自旋-2 波函数 `(N,4,4)`
    t1_yz  : X->f2 eta 的轨道秩 1 张量 `(N,4)`
    g~_X 的参考动量是 K（X 的四动量）。
    """
    K = _a2(K)
    t2 = xp.asarray(t2_y)
    t1 = xp.asarray(t1_yz)
    gt = xp.asarray(gt_perp(K))
    v = xp.einsum("egd,ed->eg", t2, t1)                 # (N,4)
    out = xp.einsum("ebg,eg->eb", gt, v)                # (N,4)
    return out * _couple(couple, K.shape[0])[:, None]


# ===================================================================== 原型 T
def T_eps_K(t1_yz, t2_y, K, couple):
    r"""eps_{a b g d} K^b t~^(1)g_(yz) t~^(2)ld_(y)，返回 `(N,4,4)`。

    自由指标是 (a,l)。tex 1102 行（2^++ 的 (f2 eta) 第 1 支的**内部**；
    P^(2)_{mu nu a l} 由**顶点层**乘）。

    **指标配对是承重**：eps 吃掉 K 与两个张量各一个指标，剩下的
    a（eps 的第 1 槽）与 l（t^(2) 的第 1 槽）自由。
    """
    K = _a2(K)
    eps = xp.asarray(_C.leci_four(), dtype=float)       # (4,4,4,4)
    t1 = xp.asarray(t1_yz)                              # (N,4)
    t2 = xp.asarray(t2_y)                               # (N,4,4)
    out = xp.einsum("abgd,eb,eg,eld->eal", eps, K, t1, t2)
    return out * _couple(couple, K.shape[0])[:, None, None]


def T_partial(t2_yz, t2_y, couple):
    r"""t~^(2)gs_(yz) t~^(2)d_s(y)，返回 `(N,4,4)`，自由指标 (g,d)。

    tex 1082 行（1^-+）：S_gd t~^(2)gs_(eta f2) t~^(2)d_(12)s。
    两个秩 2 缩一个指标 -> 秩 2，再与 S 缩（在顶点层）。
    """
    a = xp.asarray(t2_yz)          # (N,4,4)
    b = xp.asarray(t2_y)           # (N,4,4)
    out = xp.einsum("egs,eds->egd", a, b)
    return out * _couple(couple, a.shape[0])[:, None, None]


# ===================================================================== 逐道分派
def channel(jpc, yz, index, mom, couple=1.0):
    r"""按 J^{PC} + (yz) + 支号造 X^{(yz)}。

    Parameters
    ----------
    jpc    : "0-+"/"0++"/"1++"/"1-+"/"2++"/"2-+"
    yz     : "f0eta"/"a0pi"/"f2eta"/"a2pi"
    index  : 支号（1/2/3），与 tex 的 i 一致
    mom    : dict，键 "psi","gamma","pip","pim","eta"，以及 "y","z"
             （X 的两个子粒子），每项 `(N,4)`
    couple : 耦合常数（标量或 `(N,)`）

    Returns
    -------
    顶点层需要的 X：标量 `(N,)` / 秩 1 `(N,4)` / 秩 2 `(N,4,4)`。
    """
    psi, q = _a2(mom["psi"]), _a2(mom["gamma"])
    K = psi - q
    n = psi.shape[0]
    gy, gz = _a2(mom["y"]), _a2(mom["z"])
    pip, pim = _a2(mom["pip"]), _a2(mom["pim"])

    # ---- J=0：标量
    if jpc in ("0-+", "0++"):
        if yz in ("f0eta", "a0pi"):
            return S_scalar(couple, n)
        tX = xp.asarray(_C.t_l(2, K, gy, gz))
        ty = xp.asarray(_C.t_l(2, gy, pip, pim))
        return S_double_dot(tX, ty) * _couple(couple, n)

    # ---- 1^++：秩 1
    if jpc == "1++":
        if yz in ("f0eta", "a0pi"):
            # 两支的张量部分相同（都是 t^(1)_(yz)），差别在顶点层的 U_2 乘 B_2
            return V_orbital(1, K, gy, gz, couple)
        t2 = xp.asarray(_C.t_l(2, gy, pip, pim))
        t1 = xp.asarray(_C.t_l(1, K, gy, gz))
        return V_gX_pair(K, t2, t1, couple)

    # ---- 1^-+：秩 2
    if jpc == "1-+":
        t2y = xp.asarray(_C.t_l(2, gy, pip, pim))
        t2yz = xp.asarray(_C.t_l(2, K, gy, gz))
        return T_partial(t2yz, t2y, couple)

    # ---- 2^++ / 2^-+：秩 2
    if jpc in ("2++", "2-+"):
        if yz in ("f0eta", "a0pi"):
            if jpc != "2-+":
                raise ValueError("%s 不该有 (f0eta)/(a0pi) 态" % jpc)
            # tex 1063 行：U_1 = eps_{mu nu a b} p^a T^{b g} q_g
            # 顶点层会自己乘 eps 和 q，所以这里只要"秩 2 张量"本身；
            # 但 T 必须是 X^{(yz)} 的秩 2 —— 即 t^(2)_{(f0 eta)}。
            return xp.asarray(_C.t_l(2, K, gy, gz)) * _couple(couple, n)[:, None, None]
        t1 = xp.asarray(_C.t_l(1, K, gy, gz))
        t2 = xp.asarray(_C.t_l(2, gy, pip, pim))
        return T_eps_K(t1, t2, K, couple)

    raise ValueError("未知 J^{PC}=%r" % jpc)


def build_U(jpc, yz, index, mom, couple=1.0, **kw):
    r"""子链张量 + 顶点层 -> 完整 U^{mu nu}，`(N,n,4,4)`。"""
    X = channel(jpc, yz, index, mom, couple=couple)
    return _V.build(jpc, X, _a2(mom["psi"]), _a2(mom["gamma"]), **kw)


#: tex 里例 8 的 34 条道
CHANNELS = {
    "0-+": [("f0eta", 1), ("a0pi", 1), ("f2eta", 1), ("a2pi", 1)],
    "1++": [("f0eta", 1), ("a0pi", 1), ("f0eta", 2), ("a0pi", 2),
            ("f2eta", 1), ("a2pi", 1), ("f2eta", 2), ("a2pi", 2)],
    "1-+": [("f2eta", 1), ("a2pi", 1), ("f2eta", 2), ("a2pi", 2)],
    "2++": [("f2eta", 1), ("a2pi", 1), ("f2eta", 2), ("a2pi", 2),
            ("f2eta", 3), ("a2pi", 3)],
    "2-+": [("f0eta", 1), ("a0pi", 1), ("f0eta", 2), ("a0pi", 2),
            ("f0eta", 3), ("a0pi", 3), ("f2eta", 1), ("a2pi", 1),
            ("f2eta", 2), ("a2pi", 2), ("f2eta", 3), ("a2pi", 3)],
}


def count_channels():
    """tex 里例 8 的道数（应为 34）。"""
    return sum(len(v) for v in CHANNELS.values())
