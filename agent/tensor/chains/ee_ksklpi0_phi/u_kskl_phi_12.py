#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00655（JHEP 01 (2024) 180）$\phi\pi^0$ 拓扑：
$e^+e^- \to \phi(1^{--})\pi^0$，$\phi \to K_S^0 K_L^0$。

对应分析备忘录 `bes3memo.pdf` Eq. (5) 与 Eq. (16)：
$$U^\mu = \epsilon^{\mu\nu\lambda\sigma}\, p_{Y\sigma}\,
  \tilde{T}^{(1)}_\nu(Y, \phi, \pi^0)\, \tilde{t}^{(1)}_\lambda(\phi, K_S, K_L)$$
在 $K_S^0 \leftrightarrow K_L^0$ 交换下，$\tilde{t}^{(1)}_\lambda(\phi, K_S, K_L)$
天然反对称（$C = -1$）。四动量约定 `(x, y, z, E)`，度规 `diag(-1,-1,-1,+1)`。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import _einsum, _leci_con, _metric_axis, t_l


def u_kskl_phi_12(Y, Ks, Kl, Pi0):
    r"""$U^\mu = \epsilon^{\mu\nu\lambda\sigma} p_{Y\sigma}
    \tilde{T}^{(1)}_\nu(Y,\phi,\pi^0) \tilde{t}^{(1)}_\lambda(\phi,K_S,K_L)$，
    返回上标分量 `(N, 4)`。
    """
    res = Ks + Kl
    t_top = t_l(1, Y, res, Pi0)
    t_in = t_l(1, res, Ks, Kl)
    m_nl = _einsum("en,el->enl", t_top, t_in)
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(Y, 1), m_nl)
