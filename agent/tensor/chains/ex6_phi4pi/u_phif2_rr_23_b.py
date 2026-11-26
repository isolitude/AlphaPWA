#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""例 6：$<\phi f_2|23>_{(\rho\rho)}$，配对 (36)(45)。

文档 709–712 行。

与螺旋度级联逐道对拍（A1）到 ~5e-15。2026-10-31 以前这里写的是"A1 必然失败
（无迹化参考系）"；实际是 `T2_rr` 缩并 $P^{(2)}$ 前没升指标，已在内核里修正。见
`analyses/tensor_examples/chains/notes/ex6_phi4pi.notes.md`。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import (  # noqa: F401
    P3, T1_cov, T2_cov, T2_f2s, T2_rr, T4_cov, _einsum, _leci_con,
    _metric_axis, _raise_last, leci_four, s1_from_T2,
)


def u_phif2_rr_23_b(psi, phi, f2, Kp, Km, Pip, Pim, Pip2, Pim2):
    r"""配对 (36)(45)"""
    p3_con = _raise_last(P3(psi), 6)
    return _einsum("eijklmn,ejk,elm,en->ei", p3_con,
                   T2_cov(psi, phi, f2), T2_rr(f2, Pip, Pim2, Pip2, Pim),
                   T1_cov(phi, Kp, Km))
