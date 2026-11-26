#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PRL 131.031901 Eq. (1)-(2): B -> Pcs pbar, production (0,0), decay (0,1/2)."""
from __future__ import annotations

try:
    from ...kernels.paper_helicity import pcs_wave
except ImportError:
    from paper_helicity import pcs_wave


def Pcs_B_L0S0_R_L0S_half(mup, mum, p, pim, pbar, *,
                          radius=3.0, q0=None, alpha=0.758,
                          phi=-0.11344640137963143):
    """Pcs nominal wave: production (L=0, S=0), decay (l=0, s=1/2)."""
    return pcs_wave(mup, mum, p, pim, pbar, l=0, s=0, ell=0, spin=0.5,
                    radius=radius, q0=q0, alpha=alpha, phi=phi)
