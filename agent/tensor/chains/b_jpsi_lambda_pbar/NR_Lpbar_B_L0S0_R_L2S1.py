#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PRL 131.031901 Eq. (1)-(2): B -> NR(Lambda pbar) psi, production (0,0), decay (2,1)."""
from __future__ import annotations

try:
    from ...kernels.paper_helicity import kstar_wave
except ImportError:
    from paper_helicity import kstar_wave


def NR_Lpbar_B_L0S0_R_L2S1(mup, mum, p, pim, pbar, *,
                           radius=3.0, q0=None, alpha=0.758,
                           phi=-0.11344640137963143):
    """K*-type nominal wave: production (L=0, S=0), decay (l=2, s=1)."""
    return kstar_wave(mup, mum, p, pim, pbar, l=0, s=0, ell=2, spin=1,
                      radius=radius, q0=q0, alpha=alpha, phi=phi)
