#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00670: $\psi(3686) \to h_1(1^{+-})\eta$, $h_1 \to \phi\eta'$, SS wave."""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import Gt_con, T1_cov


def u_pee_h1_SS_eta(psi, Kp, Km, Eta, Etap):
    phi = Kp + Km
    h1 = phi + Etap
    return xp.einsum("eij,ej->ei", Gt_con(h1), T1_cov(phi, Kp, Km))
