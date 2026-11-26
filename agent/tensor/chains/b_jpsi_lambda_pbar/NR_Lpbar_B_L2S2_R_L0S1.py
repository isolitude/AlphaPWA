#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PRL 131.031901 Eq. (1)-(2): B -> NR(Lambda pbar) psi, production (2,2), decay (0,1)."""
from __future__ import annotations

try:
    from ...kernels.paper_helicity import kstar_wave
except ImportError:
    from paper_helicity import kstar_wave


def NR_Lpbar_B_L2S2_R_L0S1(mup, mum, p, pim, pbar, *,
                           radius=3.0, q0=None, alpha=0.758,
                           phi=-0.11344640137963143):
    """K*-type nominal wave: production (L=2, S=2), decay (l=0, s=1)."""
    return kstar_wave(mup, mum, p, pim, pbar, l=2, s=2, ell=0, spin=1,
                      radius=radius, q0=q0, alpha=alpha, phi=phi)
