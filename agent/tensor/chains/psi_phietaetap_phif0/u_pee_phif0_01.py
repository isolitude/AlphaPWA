#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BESIII BAM-00670: $\psi(3686) \to \phi f_0(\mathrm{NR})$ S-wave $(0,1)$."""
from __future__ import annotations

try:
    from ...kernels import _backend as _B
except ImportError:
    import _backend as _B

xp = _B.xp

from ...kernels.covariant import T1_cov, _metric_axis


def u_pee_phif0_01(psi, Kp, Km, Eta, Etap):
    phi = Kp + Km
    return _metric_axis(T1_cov(phi, Kp, Km), 1)
