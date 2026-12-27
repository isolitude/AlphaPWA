#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00655（JHEP 01 (2024) 180）$K_2^*(2^+)\bar{K}^0$ 第 (2,3) 道：
$e^+e^- \to \bar{K}_2^{*0} K_S^0$，$\bar{K}_2^{*0} \to K_L^0 \pi^0$。

对应分析备忘录 `bes3memo.pdf` Eq. (11)：
$$U^\mu_{23} = \epsilon^{\mu\nu\lambda\sigma}\, p_{Y\sigma}\,
  \tilde{T}^{(2)}_{\nu\alpha}(Y, K_2^*, K_S)\,
  \tilde{t}^{(2)}{}_\lambda{}^\alpha(K_2^*, K_L, \pi^0)$$
注意：$l=2$ 顶点在子粒子交换下均偶对称（$(-1)^2 = +1$），因此本函数保持
纯几何正号，与 `helicity_cascade` 及 `tf-pwa` 的逐道约定严格一致（两基标定
常数 $c_{13} = c_{23}$ 相同）；Eq. (16) 要求的 $C$ 宇称反对称组合
$U_{13} - U_{23}$ 在耦合层通过 $g_{23} = -g_{13}$ 施加。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import _einsum, _leci_con, _metric_axis, _raise_last, t_l


def u_kskl_k2_23(Y, Ks, Kl, Pi0):
    r"""$U^\mu_{23} = \epsilon^{\mu\nu\lambda\sigma} p_{Y\sigma}
    \tilde{T}^{(2)}_{\nu\alpha}(Y,K_2^*,K_S)
    \tilde{t}^{(2)}{}_\lambda{}^\alpha(K_2^*,K_L,\pi^0)$，返回上标分量 `(N, 4)`。
    """
    res = Kl + Pi0
    t_top = t_l(2, Y, res, Ks)
    t_in = _raise_last(t_l(2, res, Kl, Pi0), 1)
    m_nl = _einsum("ena,ela->enl", t_top, t_in)
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(Y, 1), m_nl)
