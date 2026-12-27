#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00670: $\psi(3686) \to \phi(2170)(1^{--})\eta'$, $\phi(2170) \to \phi\eta$, $\phi \to K^+K^-$."""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import T1_cov, _einsum, _leci_con, _metric_axis, leci_four


def u_pee_v_etap(psi, Kp, Km, Eta, Etap):
    leci_mu = _metric_axis(leci_four(), 0)
    leci_con = _leci_con()

    phi = Kp + Km
    rv = phi + Eta
    rv_cov = _metric_axis(rv, 1)
    t1_top_con = _metric_axis(T1_cov(psi, rv, Etap), 1)
    t1_in_cov = T1_cov(rv, phi, Eta)
    t1_kk_cov = T1_cov(phi, Kp, Km)
    return _einsum("ijkl,ej,ek,lmno,em,en,eo->ei",
                   leci_mu, psi, t1_top_con, leci_con, rv_cov, t1_in_cov, t1_kk_cov)
