"""Standalone joint charge-conjugate JAX likelihood for BESIII BAM-00913:
  - Mode 1 (m1): J/psi -> eta Lambda    Sigmabar0  (Lambda* -> Lambda eta)
  - Mode 2 (m2): J/psi -> eta Lambar    Sigma0     (Lambar* -> Lambar eta)

Written in 1-to-1 structural parallel with `likelihood.py` for direct side-by-side
comparison. Both modes share the exact same 12-element free parameter vector `args`
(4 resonance masses/widths + 4 complex partial-wave couplings), while each mode
evaluates its own data log-likelihood and its own efficiency-accepted MC integral:

    -ln L_joint(theta) = -ln L_1(theta; D_1, MC_1) - ln L_2(theta; D_2, MC_2)

Matches the simultaneous fit in BESIII BAM-00913 (PRD Sec. IV.A / Memo Sec. 3.5.2)
and native `tf-pwa` `MultiConfig([config.yml, config_cc.yml], total_same=True)`.

Data dict keys (all pure numpy arrays; `ROLES` prefixes mark per-event arrays so
each mode's data/MC can have independent event counts and be sharded independently):
  - Mode 1: `m1_data_{lam1670,lam1810,s_lam_eta}`, `m1_mc_{lam1670,lam1810,s_lam_eta}`
  - Mode 2: `m2_data_{lam1670,lam1810,s_lam_eta}`, `m2_mc_{lam1670,lam1810,s_lam_eta}`
  - Shared: `scale_lam1670`, `scale_lam1810`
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
K_FLAT = 8             # 2 (Jpsi transverse) * 2 (Lam/Lambar) * 2 (Sigmabar/Sigma)
ROLES = ("m1_data_", "m1_mc_", "m2_data_", "m2_mc_")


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


def _to_dplex(raw, sl=None):
    """Project J/psi transverse slots [0, 2], flatten to K=8, stack (Re, Im) as dplex.

    Accepts either raw Jacob-Wick spin tensors `(n_ch, N, 3, 2, 2)` (complex)
    or pre-projected dplex arrays `(2, n_ch, N, 8)` (float64).
    """
    arr = np.asarray(raw)
    if arr.ndim == 4 and arr.shape[0] == 2 and arr.shape[-1] == K_FLAT:
        if sl is not None:
            arr = arr[:, :, sl, :]
        return np.ascontiguousarray(arr, dtype=np.float64)
    if sl is not None:
        arr = arr[:, sl]
    arr = arr[:, :, KEEP_MOTHER]
    arr = arr.reshape(arr.shape[0], arr.shape[1], K_FLAT)
    return np.ascontiguousarray(np.stack([arr.real, arr.imag], axis=0), dtype=np.float64)


def pack_joint_data(m1_data, m1_mc, m2_data, m2_mc, scale_lam1670, scale_lam1810):
    """Pack two independent charge-conjugate datasets into a single flat numpy dict.

    Each of `m1_data`, `m1_mc`, `m2_data`, `m2_mc` is a 3-tuple `(t1670, t1810, s)`,
    where `t1670`/`t1810` are either raw `(2, N, 3, 2, 2)` complex spin tensors or
    `(2, 2, N, 8)` dplex arrays, and `s` is the `(N,)` array of `(Lam/Lambar + Eta)^2`.
    Each of the 4 datasets may have its own event count and detector acceptance.
    """
    out = {
        "scale_lam1670": np.asarray(scale_lam1670, dtype=np.float64),
        "scale_lam1810": np.asarray(scale_lam1810, dtype=np.float64),
    }
    for prefix, (t1670, t1810, s) in (
        ("m1_data_", m1_data),
        ("m1_mc_", m1_mc),
        ("m2_data_", m2_data),
        ("m2_mc_", m2_mc),
    ):
        d1670 = _to_dplex(t1670)
        d1810 = _to_dplex(t1810)
        s_arr = np.ascontiguousarray(s, dtype=np.float64)
        n = s_arr.shape[0]
        if d1670.shape[2] != n or d1810.shape[2] != n:
            raise ValueError(
                "%s event count mismatch: t1670=%d, t1810=%d, s=%d"
                % (prefix, d1670.shape[2], d1810.shape[2], n)
            )
        out[prefix + "lam1670"] = d1670
        out[prefix + "lam1810"] = d1810
        out[prefix + "s_lam_eta"] = s_arr
    return out


def load_data(case_dir, basis, n_data1=0, n_mc1=0, n_data2=None, n_mc2=None):
    """Load joint-fit numpy arrays from `case_dir` using two disjoint event halves.

    Under C conjugation (Lam 1/2+ <-> Lambar 1/2-, Sigmabar 1/2- <-> Sigma 1/2+,
    Lam(1670) 1/2- <-> Lambar(1670) 1/2+, Lam(1810) 1/2+ <-> Lambar(1810) 1/2-),
    the Mode 2 Jacob-Wick spin tensors are identical to Mode 1 on the corresponding
    4-momentum tuple `(Lambar, Sigma, Eta)`. Here the case's single phase-space cache
    is split into two disjoint halves (`[0, half)` for Mode 1, `[half, n_total)` for
    Mode 2); for real separate Mode 1 / Mode 2 files, call `pack_joint_data(...)`.

    When `n_data2` / `n_mc2` are omitted (`None`), they mirror `n_data1` / `n_mc1`
    so 2-count drivers (`agent.likelihood.fit --n-data N --n-mc M`) slice both modes
    symmetrically; pass explicit `n_data2` / `n_mc2` (`0` = full half-cache) when
    testing unequal Mode 1 / Mode 2 sample sizes.
    """
    if n_data2 is None:
        n_data2 = n_data1
    if n_mc2 is None:
        n_mc2 = n_mc1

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

    half = n_total // 2
    n_d1 = int(min(n_data1 or half, half))
    n_m1 = int(min(n_mc1 or half, half))
    n_d2 = int(min(n_data2 or (n_total - half), n_total - half))
    n_m2 = int(min(n_mc2 or (n_total - half), n_total - half))

    sl_d1 = slice(0, n_d1)
    sl_m1 = slice(half - n_m1, half)
    sl_d2 = slice(half, half + n_d2)
    sl_m2 = slice(n_total - n_m2, n_total)

    with np.load(os.path.join(case_dir, "data", "momenta.npz")) as mom:
        s_lam_eta = _pair_s(mom["Lam"], mom["Eta"])

    return pack_joint_data(
        m1_data=(t1670[:, sl_d1], t1810[:, sl_d1], s_lam_eta[sl_d1]),
        m1_mc=(t1670[:, sl_m1], t1810[:, sl_m1], s_lam_eta[sl_m1]),
        m2_data=(t1670[:, sl_d2], t1810[:, sl_d2], s_lam_eta[sl_d2]),
        m2_mc=(t1670[:, sl_m2], t1810[:, sl_m2], s_lam_eta[sl_m2]),
        scale_lam1670=start["scale"]["lam1670"],
        scale_lam1810=start["scale"]["lam1810"],
    )


def initial_args(case_dir, basis):
    """Return the shared 12-element free parameter vector in normalized coordinates."""
    start = _read_fit_start(case_dir, basis)
    return np.array([row["value"] for row in start["free"]], dtype=np.float64)


def _family_amp(tensor_dplex, bw_dplex, g_re, g_im, scale):
    """Coherent sum over channels within one resonance family: (2, N, K)."""
    g = dconstruct(g_re * scale, g_im * scale)          # (2, n_ch)
    v = deinsum("cek,e->cek", tensor_dplex, bw_dplex)   # multiply lineshape per channel first
    return deinsum("c,cek->ek", g, v)                   # coherent sum over channels


def intensity(args, data, prefix):
    """Unnormalized differential intensity I(e) = sum_{k=0..7} |A(e, k)|^2.

    Identical to single-mode `likelihood.intensity`, evaluated for any `prefix`
    in `ROLES = ("m1_data_", "m1_mc_", "m2_data_", "m2_mc_")`.
    """
    s = data[prefix + "s_lam_eta"]

    # Family 0: Lambda(1670) / Lambar(1670), x[0]=mass, x[1]=width, x[2..5]=couplings
    bw_1670 = BW(args[0], args[1], s)
    g1670_re = jnp.stack([args[2], args[4]])
    g1670_im = jnp.stack([args[3], args[5]])
    amp_1670 = _family_amp(
        data[prefix + "lam1670"], bw_1670, g1670_re, g1670_im, data["scale_lam1670"]
    )

    # Family 1: Lambda(1810) / Lambar(1810), x[6]=mass, x[7]=width, x[8..11]=couplings
    bw_1810 = BW(args[6], args[7], s)
    g1810_re = jnp.stack([args[8], args[10]])
    g1810_im = jnp.stack([args[9], args[11]])
    amp_1810 = _family_amp(
        data[prefix + "lam1810"], bw_1810, g1810_re, g1810_im, data["scale_lam1810"]
    )

    total = amp_1670 + amp_1810
    return jnp.sum(dabs(total), axis=-1)


def mode_likelihood(args, data, mode_prefix):
    """Unbinned NLL for one mode: -sum_data log I(e) + N_data * log(<I>_mc)."""
    tiny = jnp.finfo(jnp.float64).tiny
    i_data = intensity(args, data, mode_prefix + "data_")
    i_mc = intensity(args, data, mode_prefix + "mc_")
    n_data = i_data.shape[0]
    return (
        -jnp.sum(jnp.log(jnp.maximum(i_data, tiny)))
        + n_data * jnp.log(jnp.maximum(jnp.mean(i_mc), tiny))
    )


def likelihood(args, data):
    """Joint charge-conjugate NLL: L_joint(theta) = L_m1(theta) + L_m2(theta).

    Both modes share `args` while keeping independent MC normalization integrals
    `N_D1 * log(<I_1>_MC1)` and `N_D2 * log(<I_2>_MC2)` so unequal sample sizes
    and asymmetric detector acceptances eps_1(xi) != eps_2(xi) are handled exactly.
    """
    return mode_likelihood(args, data, "m1_") + mode_likelihood(args, data, "m2_")
