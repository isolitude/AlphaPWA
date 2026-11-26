#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""例 6：$<\phi f_2|22>_{(f_2\sigma)}$ 的单指派道，配对 (34)(56)，f₂(1270) = (34)，σ = (56)。

文档 741–748 行。文档把同一配对的两种指派（哪一对 π 是 $f_2(1270)$）写在一个分波振幅里、共用一个
耦合（`T2_f2s` 是两项等权和）。螺旋度级联一条道对应一棵树，所以这里只取一项
（`T2_f2s_one`）；与同配对的另一条单指派道耦合相等时即还原文档的写法。
见 `analyses/tensor_examples/specs/ex6_phi4pi_f2s.toml` 文件头。
"""
from __future__ import annotations

try:                      # 包内（正常路径）
    from ...kernels import _backend as _B
except ImportError:       # 被 emitter 内联进产物脚本后
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import (  # noqa: F401
    P3, T1_cov, T2_cov, T2_f2s_one, T2_rr, T4_cov, _einsum, _leci_con,
    _metric_axis, _raise_last, leci_four, s1_from_T2,
)


def u_phif2_f2s_22_f34(psi, phi, f2, Kp, Km, Pip, Pim, Pip2, Pim2):
    r"""配对 (34)(56)，f₂(1270) = (34)，σ = (56)"""
    leci_cov, leci_con = leci_four(), _leci_con()
    psi_cov = _metric_axis(psi, 1)
    t2_top = _metric_axis(T2_cov(psi, phi, f2), 1)
    t2_fs_c = _metric_axis(T2_f2s_one(f2, Pip, Pim, Pip2, Pim2), 1)
    t1_con = _metric_axis(T1_cov(phi, Kp, Km), 1)
    return (_einsum("ijkl,ej,emk,lnop,enm,eo,ep->ei",
                    leci_con, psi_cov, t2_top, leci_cov, t2_fs_c, psi, t1_con)
            + _einsum("ijkl,ej,emk,mnop,enl,eo,ep->ei",
                      leci_con, psi_cov, t2_top, leci_cov, t2_fs_c, psi, t1_con))
