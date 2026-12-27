#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00655（JHEP 01 (2024) 180）$K_2^*(2^+)\bar{K}^0$ 第 (1,3) 道：
$e^+e^- \to K_2^{*0} K_L^0$，$K_2^{*0} \to K_S^0 \pi^0$。

对应分析备忘录 `bes3memo.pdf` Eq. (12)：
$$U^\mu_{13} = \epsilon^{\mu\nu\lambda\sigma}\, p_{Y\sigma}\,
  \tilde{T}^{(2)}_{\nu\alpha}(Y, K_2^*, K_L)\,
  \tilde{t}^{(2)}{}_\lambda{}^\alpha(K_2^*, K_S, \pi^0)$$
四动量约定 `(x, y, z, E)`，度规 `diag(-1,-1,-1,+1)`。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import _einsum, _leci_con, _metric_axis, _raise_last, t_l


def u_kskl_k2_13(Y, Ks, Kl, Pi0):
    r"""$U^\mu_{13} = \epsilon^{\mu\nu\lambda\sigma} p_{Y\sigma}
    \tilde{T}^{(2)}_{\nu\alpha}(Y,K_2^*,K_L)
    \tilde{t}^{(2)}{}_\lambda{}^\alpha(K_2^*,K_S,\pi^0)$，返回上标分量 `(N, 4)`。
    """
    res = Ks + Pi0
    t_top = t_l(2, Y, res, Kl)
    t_in = _raise_last(t_l(2, res, Ks, Pi0), 1)
    m_nl = _einsum("ena,ela->enl", t_top, t_in)
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(Y, 1), m_nl)
