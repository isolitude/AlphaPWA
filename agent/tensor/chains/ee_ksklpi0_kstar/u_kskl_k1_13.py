#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00655（JHEP 01 (2024) 180）$K^*(1^-)\bar{K}^0$ 第 (1,3) 道：
$e^+e^- \to K^{*0} K_L^0$，$K^{*0} \to K_S^0 \pi^0$。

对应分析备忘录 `bes3memo.pdf` Eq. (9)：
$$U^\mu_{13} = \epsilon^{\mu\nu\lambda\sigma}\, p_{Y\sigma}\,
  \tilde{T}^{(1)}_\nu(Y, K^*, K_L)\, \tilde{t}^{(1)}_\lambda(K^*, K_S, \pi^0)$$
四动量约定 `(x, y, z, E)`，度规 `diag(-1,-1,-1,+1)`。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import _einsum, _leci_con, _metric_axis, t_l


def u_kskl_k1_13(Y, Ks, Kl, Pi0):
    r"""$U^\mu_{13} = \epsilon^{\mu\nu\lambda\sigma} p_{Y\sigma}
    \tilde{T}^{(1)}_\nu(Y,K^*,K_L) \tilde{t}^{(1)}_\lambda(K^*,K_S,\pi^0)$，
    返回上标分量 `(N, 4)`。
    """
    res = Ks + Pi0
    t_top = t_l(1, Y, res, Kl)
    t_in = t_l(1, res, Ks, Pi0)
    m_nl = _einsum("en,el->enl", t_top, t_in)
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(Y, 1), m_nl)
