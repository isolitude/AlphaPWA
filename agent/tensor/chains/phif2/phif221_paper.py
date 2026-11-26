#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""论文 Eq.(42) 原式：<phi f_2|21>，不对内层分析器施加母系投影。

返回上标四流 T^{mu alpha} S_{alpha nu} v^nu，分量顺序为 (x,y,z,E)。
所有输入四动量必须属于同一参考系，无需预先 boost 到子粒子静止系。
与现有道函数一样，包含轨道位垒因子，不包含共振传播子和拟合耦合。
外层 T 保留论文定义的母系轨道投影；本文件不替换 phif221 的生产实现。
"""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

from ...kernels.covariant import T1_cov, T2_cov, _raise_last

xp = _B.xp


def phif221_paper(psi, phi, f2, Kp, Km, Pip, Pim):
    r"""Eq.(42)：$U^\mu=\mathcal T^{(2)\mu\alpha}S_{\alpha\nu}v^\nu$。"""
    orbital_upper = _raise_last(T2_cov(psi, phi, f2), 2)
    tensor_lower = T2_cov(f2, Pip, Pim)
    vector_upper = _raise_last(T1_cov(phi, Kp, Km), 1)
    return xp.einsum("eia,eab,eb->ei", orbital_upper, tensor_lower, vector_upper)
