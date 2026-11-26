#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""例 6：$<\phi f_2|01>_{(\rho\rho)}$，配对 (36)(45)。

文档 695–696 行：

$$
<\phi f_2|01>_{(\rho\rho)} = T^{(f_2)\mu\nu}_{(\rho\rho)}
\tilde t^{(1)}_{(12)\nu} f^{(\phi)}_{(12)}f^{(f_2)}_{(\rho\rho)}
$$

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
    T1_cov, T2_cov, T2_f2s, T2_rr, _einsum, _raise_last, s1_from_T2,
)


def u_phif2_rr_01_b(psi, phi, f2, Kp, Km, Pip, Pim, Pip2, Pim2):
    r"""配对 (36)(45)"""
    t2_rr = T2_rr(f2, Pip, Pim2, Pip2, Pim)
    return s1_from_T2(psi, t2_rr, T1_cov(phi, Kp, Km))
