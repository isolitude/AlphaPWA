#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""$\psi\to\gamma f_0\to\gamma\pi^+\pi^-$：唯一的独立振幅。

文档 849–853 行：

    U^{\mu\nu}_{\gamma f_0}=g^{\mu\nu}f^{(f_0)}

理由：$e_\mu p_\psi^\mu=e_\mu q^\mu=0$，$e$ 只能与 $\psi^\mu$ 收缩。

**返回 `(N,2,4)`，不是 `(N,4)`** —— 第 1 轴是光子的两个**横向支**
$(\hat x_q,\hat y_q)$。为什么不合成一个 `(N,4)`：两支在强度里是
**非相干**求和的（实测 $|W_x+W_y|^2\ne|W_x|^2+|W_y|^2$，见
`test_radiative.py`），合成一个就会丢掉干涉结构。

这使本道**不能**直接进现有 `(n_ch,N,3)` cache —— 需要的改动（末轴 3→6）
写在 `specs/ex7_radiative_f0.toml` 末尾。

光子与 $f_0$ 的四动量由末态反解（与数据准备阶段的重建一致）：

    f_0 = Pip + Pim
    q   = psi - f_0

四动量约定 `(x,y,z,E)`。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
    from ...kernels import radiative as _R
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B
    import radiative as _R

xp = _B.xp


def u_gf0(psi, Pip, Pim):
    r"""$\psi\to\gamma f_0$，返回 `(N,2,4)`（光子横向支 x, y）。

    $U^{\mu\nu}=g^{\mu\nu}$ 经 `contract_rank2_to_vector` 把光子腿缩并掉，
    得到 $\psi$ 侧的一个矢量 —— 但因为有两个横向支，结果是两行。
    """
    f = Pip + Pim                     # = f_0
    q = psi - f                       # 无质量光子
    U = _R.U_f0(psi, q, f)            # (N,4,4)
    return _R.contract_rank2_to_vector(U, q)      # (N,2,4)
