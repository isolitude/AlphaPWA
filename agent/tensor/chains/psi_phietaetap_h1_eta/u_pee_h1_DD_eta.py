#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00670: $\psi(3686) \to h_1(1^{+-})\eta$, $h_1 \to \phi\eta'$, DD wave."""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import T1_cov, T2_cov, _metric_axis, _raise_last


def u_pee_h1_DD_eta(psi, Kp, Km, Eta, Etap):
    phi = Kp + Km
    h1 = phi + Etap
    t2_top_con = _raise_last(T2_cov(psi, h1, Eta), 2)
    t2_in_cov = T2_cov(h1, phi, Etap)
    t1_con = _metric_axis(T1_cov(phi, Kp, Km), 1)
    return xp.einsum("eij,ejk,ek->ei", t2_top_con, t2_in_cov, t1_con)
