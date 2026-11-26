#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PRL 131.031901 Eq. (1)-(2): B -> NR(psi pbar) Lambda, production (0,0), decay (1,3/2)."""
from __future__ import annotations

try:
    from ...kernels.paper_helicity import pn_wave
except ImportError:
    from paper_helicity import pn_wave


def NR_psipbar_B_L0S0_R_L1S_3half(mup, mum, p, pim, pbar, *,
                                  radius=3.0, q0=None, alpha=0.758,
                                  phi=-0.11344640137963143):
    """Pn-type nominal wave: production (L=0, S=0), decay (l=1, s=3/2)."""
    return pn_wave(mup, mum, p, pim, pbar, l=0, s=0, ell=1, spin=1.5,
                   radius=radius, q0=q0, alpha=alpha, phi=phi)
