"""Per-case JAX likelihood for BESIII BAM-00913: J/psi -> eta Lambda Sigmabar0.

Single-basis Jacob-Wick (`helicity_cascade`) open-spin amplitude model:
  - lam1670 (J^P = 1/2-, BW floating m/Gamma): 2 channels (l1s0, l1s1), s = (Lam + Eta)^2
  - lam1810 (J^P = 1/2+, BW floating m/Gamma): 2 channels (l0s1, l2s1), s = (Lam + Eta)^2

Initial state is e+e- -> J/psi(1--) with transverse polarization (axis-2 slots [0, 2]
for m_Jpsi = -1, +1) and open final-state baryon spins Lam (2) x Sigmabar (2),
flattened in `load_data` to K = 2 * 2 * 2 = 8 columns.
"""
from __future__ import annotations

import os
import tomllib

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax                                                            # noqa: E402
import jax.numpy as jnp                                               # noqa: E402

jax.config.update("jax_enable_x64", True)

from agent.likelihood.formulas.dplex import (                         # noqa: E402
    BW,
    dabs,
    dconstruct,
    deinsum,
)

N_FREE = 12
KEEP_MOTHER = [0, 2]   # e+e- -> J/psi(1--) transverse m_Jpsi in {-1, +1}
K_FLAT = 8             # 2 (Jpsi transverse) * 2 (Lam) * 2 (Sigmabar)


def _pair_s(p_a, p_b):
    """Squared invariant mass (E^2 - |p|^2) for 4-momenta in (x, y, z, E) layout."""
    tot = np.asarray(p_a, dtype=np.float64) + np.asarray(p_b, dtype=np.float64)
    return tot[:, 3] ** 2 - np.sum(tot[:, :3] ** 2, axis=1)


def _read_fit_start(case_dir, basis):
    if basis != "helicity_cascade":
        raise SystemExit(
            "jpsi_etalam_sigmabar_bam913 only provides helicity_cascade, got %r"
            % (basis,)
        )
    path = os.path.join(case_dir, "params", "fit_start.%s.toml" % basis)
    with open(path, "rb") as fh:
        start = tomllib.load(fh)
    if len(start["free"]) != N_FREE:
        raise SystemExit(
            "fit_start.%s.toml has %d free args, expected %d"
            % (basis, len(start["free"]), N_FREE)
        )
    return start


def _slice_and_dplex(raw, sl):
    """Slice events, project J/psi transverse slots [0, 2], flatten to K=8, stack (Re, Im)."""
    arr = raw[:, sl][:, :, KEEP_MOTHER]
    arr = arr.reshape(arr.shape[0], arr.shape[1], K_FLAT)
    return np.ascontiguousarray(np.stack([arr.real, arr.imag], axis=0), dtype=np.float64)


def load_data(case_dir, basis, n_data=0, n_mc=0):
    """Load precomputed Jacob-Wick tensors, s_{Lam,Eta}, and per-channel scales as numpy arrays."""
    start = _read_fit_start(case_dir, basis)

    t1670 = np.load(
        os.path.join(case_dir, "tensors", "jpsi_lam1670", basis, "jpsi_lam1670_spin.npy")
    )
    t1810 = np.load(
        os.path.join(case_dir, "tensors", "jpsi_lam1810", basis, "jpsi_lam1810_spin.npy")
    )
    n_total = int(t1670.shape[1])
    if int(t1810.shape[1]) != n_total:
        raise SystemExit("tensor event count mismatch: %d vs %d" % (n_total, t1810.shape[1]))

    n_data = int(min(n_data or n_total, n_total))
    n_mc = int(min(n_mc or n_total, n_total))
    sl_data = slice(0, n_data)
    sl_mc = slice(n_total - n_mc, n_total)

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        s_lam_eta = _pair_s(mom["Lam"], mom["Eta"])

    return {
        "data_lam1670": _slice_and_dplex(t1670, sl_data),
        "data_lam1810": _slice_and_dplex(t1810, sl_data),
        "data_s_lam_eta": np.ascontiguousarray(s_lam_eta[sl_data], dtype=np.float64),
        "mc_lam1670": _slice_and_dplex(t1670, sl_mc),
        "mc_lam1810": _slice_and_dplex(t1810, sl_mc),
        "mc_s_lam_eta": np.ascontiguousarray(s_lam_eta[sl_mc], dtype=np.float64),
        "scale_lam1670": np.asarray(start["scale"]["lam1670"], dtype=np.float64),
        "scale_lam1810": np.asarray(start["scale"]["lam1810"], dtype=np.float64),
    }


def initial_args(case_dir, basis):
    """Return the 12-element free parameter vector in normalized coordinates."""
    start = _read_fit_start(case_dir, basis)
    return np.array([row["value"] for row in start["free"]], dtype=np.float64)


def _family_amp(tensor_dplex, bw_dplex, g_re, g_im, scale):
    """Coherent sum over channels within one resonance family: (2, N, K)."""
    g = dconstruct(g_re * scale, g_im * scale)          # (2, n_ch)
    v = deinsum("cek,e->cek", tensor_dplex, bw_dplex)   # multiply lineshape per channel first
    return deinsum("c,cek->ek", g, v)                   # coherent sum over channels


def intensity(args, data, prefix):
    """Total unnormalized differential intensity I(e) = sum_{k=0..7} |A(e, k)|^2."""
    s = data[prefix + "s_lam_eta"]

    # Family 0: Lambda(1670) (1/2-), x[0]=mass, x[1]=width, x[2..5]=couplings
    bw_1670 = BW(args[0], args[1], s)
    g1670_re = jnp.stack([args[2], args[4]])
    g1670_im = jnp.stack([args[3], args[5]])
    amp_1670 = _family_amp(
        data[prefix + "lam1670"], bw_1670, g1670_re, g1670_im, data["scale_lam1670"]
    )

    # Family 1: Lambda(1810) (1/2+), x[6]=mass, x[7]=width, x[8..11]=couplings
    bw_1810 = BW(args[6], args[7], s)
    g1810_re = jnp.stack([args[8], args[10]])
    g1810_im = jnp.stack([args[9], args[11]])
    amp_1810 = _family_amp(
        data[prefix + "lam1810"], bw_1810, g1810_re, g1810_im, data["scale_lam1810"]
    )

    total = amp_1670 + amp_1810
    return jnp.sum(dabs(total), axis=-1)


def likelihood(args, data):
    """Unbinned negative log-likelihood: -sum_data log I(e) + N_data * log(<I>_mc)."""
    tiny = jnp.finfo(jnp.float64).tiny
    i_data = intensity(args, data, "data_")
    i_mc = intensity(args, data, "mc_")
    n_data = i_data.shape[0]
    return (
        -jnp.sum(jnp.log(jnp.maximum(i_data, tiny)))
        + n_data * jnp.log(jnp.maximum(jnp.mean(i_mc), tiny))
    )
