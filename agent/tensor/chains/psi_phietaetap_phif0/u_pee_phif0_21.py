#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00670: $\psi(3686) \to \phi f_0(\mathrm{NR})$ D-wave $(2,1)$."""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import T1_cov, T2_cov, _raise_last


def u_pee_phif0_21(psi, Kp, Km, Eta, Etap):
    phi = Kp + Km
    f0 = Eta + Etap
    t2_con = _raise_last(T2_cov(psi, phi, f0), 2)
    t1_cov = T1_cov(phi, Kp, Km)
    return xp.einsum("eij,ej->ei", t2_con, t1_cov)
