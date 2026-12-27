#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00655（JHEP 01 (2024) 180）$K^*(1^-)\bar{K}^0$ 第 (2,3) 道：
$e^+e^- \to \bar{K}^{*0} K_S^0$，$\bar{K}^{*0} \to K_L^0 \pi^0$。

对应分析备忘录 `bes3memo.pdf` Eq. (10) 与 Eq. (16) 的 $C$ 宇称反对称组合：
通过交换内层子粒子顺序 `(\pi^0, K_L)` 引入 $(-1)^1 = -1$ 因子，与 spec
`tree = { Y = ["kstar", "Ks"], kstar = ["Pi0", "Kl"] }` 及 `tf-pwa` 严格同号，
使 $U_{23}(K_S, K_L, \pi^0) = -U_{13}(K_L, K_S, \pi^0)$。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import _einsum, _leci_con, _metric_axis, t_l


def u_kskl_k1_23(Y, Ks, Kl, Pi0):
    r"""$U^\mu_{23} = \epsilon^{\mu\nu\lambda\sigma} p_{Y\sigma}
    \tilde{T}^{(1)}_\nu(Y,K^*,K_S) \tilde{t}^{(1)}_\lambda(K^*,\pi^0,K_L)$，
    返回上标分量 `(N, 4)`。
    """
    res = Kl + Pi0
    t_top = t_l(1, Y, res, Ks)
    t_in = t_l(1, res, Pi0, Kl)
    m_nl = _einsum("en,el->enl", t_top, t_in)
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(Y, 1), m_nl)
