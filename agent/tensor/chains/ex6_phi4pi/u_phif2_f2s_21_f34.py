#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""例 6：$<\phi f_2|21>_{(f_2\sigma)}$ 的单指派道，配对 (34)(56)，f₂(1270) = (34)，σ = (56)。

文档 738–740 行。文档把同一配对的两种指派（哪一对 π 是 $f_2(1270)$）写在一个分波振幅里、共用一个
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
    T1_cov, T2_cov, T2_f2s_one, T2_rr, _einsum, _raise_last, s1_from_T2, contract_T2_s1,
)


def u_phif2_f2s_21_f34(psi, phi, f2, Kp, Km, Pip, Pim, Pip2, Pim2):
    r"""配对 (34)(56)，f₂(1270) = (34)，σ = (56)"""
    w = s1_from_T2(psi, T2_f2s_one(f2, Pip, Pim, Pip2, Pim2), T1_cov(phi, Kp, Km))
    return contract_T2_s1(T2_cov(psi, phi, f2), w)
