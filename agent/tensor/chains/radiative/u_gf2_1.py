#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""$\psi\to\gamma f_2\to\gamma\pi^+\pi^-$：第 1$ 个协变张量。

文档 855–877 行给了三个：

    U_1^{mu nu} = t~(2)^{mu nu}
    U_2^{mu nu} = g^{mu nu} p_psi^a p_psi^b t~(2)_{ab} B_l
    U_3^{mu nu} = q^mu t~(2)^{nu}{}_a p_psi^a B_l

本道取第 1$ 个（`U_fJ_set` 返回的第 0$ 个）。

**返回 `(N,2,4)`** —— 第 1 轴是光子两个横向支（`x_q, y_q`），两支撑成
$\{q,K\}$ 的补空间。两支在强度里**非相干**求和，见 `u_gf0.py` 的说明。

$f_2=$\pi^++\pi^-$、$q=\psi-f_2$ 由末态反解。四动量约定 `(x,y,z,E)`。

⚠️ 位垒 $B_l$：宇称要求 $l$ 偶（$P_\psi P_\gamma P_f=(-1)(-1)(+1)=+1$），
   最小 $l=0\to B_0=1$。文档 Fig.1 在讨论"分子项"时用的是
   $Q^2B_2(Q)$ —— 那是**额外**的 s 依赖，不属于最小完备集。这里取最小 $l$，
   与 "3 条 = 最小完备集" 的口径一致。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
    from ...kernels import radiative as _R
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B
    import radiative as _R

xp = _B.xp


def u_gf2_1(psi, Pip, Pim):
    r"""$\psi\to\gamma f_2$ 的第 1$ 个协变张量，返回 `(N,2,4)`。"""
    f = Pip + Pim                     # = f_2
    q = psi - f                       # 无质量光子
    U = _R.U_fJ_set(psi, q, f, 2, Pip, Pim)       # (N,3,4,4)
    return _R.contract_rank2_to_vector(U[:, 0], q)   # (N,2,4)
