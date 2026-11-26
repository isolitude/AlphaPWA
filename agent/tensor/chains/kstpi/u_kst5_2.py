#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""$U^\mu_{K^*_5}$ 第二项：$\psi\to K^*_5(5^-)\pi^-$，$K^*_5\to\phi\pi^+$，$\phi\to K^+K^-$

与 [`u_kst5_1.py`](u_kst5_1.py) 是同一个公式，只把 $\pi^+\leftrightarrow\pi^-$ 对调：
$K^*_5=(1,2,3)$，旁观者是 $\pi^-$（粒子 4）。树与 spec `u_kst5_2` 的 `tree` 一致：
`psi2s -> (Kstar, Pim)`，`Kstar -> (phi, Pip)`。

推导与验证见 [`KST5_DERIVATION.md`](KST5_DERIVATION.md)。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import (
    _einsum, _leci_con, _metric_axis, _raise_last, leci_four, t_l, T1_cov
)


def u_kst5_2(psi, phi, f2, Kp, Km, Pip, Pim):
    kst5 = Kp + Km + Pip                               # 旁观者 Pim 之外的三个粒子
    phi_ = Kp + Km
    t_top_up = _raise_last(t_l(5, psi, kst5, Pim), 4)  # \tilde T^{(5)}_{nu}^{ABCD}
    t_in_mix = _metric_axis(t_l(5, kst5, phi_, Pip), 1)  # \tilde t^{(5)\gamma}_{ABCD}
    v_con = _metric_axis(T1_cov(phi_, Kp, Km), 1)      # \tilde t^{(1)\delta}_{(12)}
    w = _einsum("abgd,eb,ed->eag", leci_four(), kst5, v_con)
    m0 = _einsum("enABCD,elg,egABCD->enl", t_top_up, w, t_in_mix)
    m1 = _einsum("enABCD,eAg,eglBCD->enl", t_top_up, w, t_in_mix)
    m_nl = (m0 + 4.0 * m1) / 5.0
    return _einsum("mnls,es,enl->em", _leci_con(), _metric_axis(psi, 1), m_nl)
