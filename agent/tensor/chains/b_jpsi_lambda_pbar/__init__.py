"""`chain.name = "b_jpsi_lambda_pbar"` —— B⁻ → J/ψ Λ p̄ 论文手写螺旋度公式道。

按生成器 `chains/<chain>/<channel>.py` 约定存放 9 条 nominal LS 波：
  * NR(Λ p̄)   (6 条)：`NR_Lpbar_B_L{0,1,2}S{0,1,2}_R_L{0,2}S1`
  * NR(J/ψ p̄) (2 条)：`NR_psipbar_B_L0S0_R_L1S_{half,3half}`
  * Pcs        (1 条)：`Pcs_B_L0S0_R_L0S_half`

每条道函数签名为 `def <channel>(mup, mum, p, pim, pbar, *, radius=..., q0=None, alpha=..., phi=...)`，
接收 `(N, 4)` 的 `(E, px, py, pz)` 四动量，返回 `(N, 2, 2, 2)` 复数组，后三轴固定为
`(pbar, p, delta_mu)`（分别为 `(-1/2, +1/2)`、`(-1/2, +1/2)`、`(-1, +1)`）。
"""
from __future__ import annotations

import math


def channel_kwargs(spec, chain, channel_name):
    """从 spec / chain 推导论文手写道的可选关键字参数（radius / alpha / phi / q0）。"""
    nodes = chain["nodes"]
    top = nodes[chain["top"]]
    lam = nodes.get("Lambda") or {}
    kw = {
        "radius": float(top.get("barrier_radius", 3.0)),
        "alpha": float(lam.get("alpha", 0.758)),
        "phi": float(lam.get("phi", -math.radians(6.5))),
    }
    res_name = None
    for d in top.get("daughters", []):
        if d not in ("psi", "Lambda", "pbar"):
            res_name = d
            break
    q0_prod = top.get("barrier_q0")
    q0_dec = (nodes.get(res_name) or {}).get("barrier_q0") if res_name else None
    if q0_prod is not None or q0_dec is not None:
        kw["q0"] = (q0_prod, q0_dec)
    return kw


def spin_metadata(spec, chain, channels):
    """生成 `.npy.json` sidecar 元数据，描述论文约化螺旋度自旋轴与约定。"""
    nodes = chain["nodes"]
    top = nodes[chain["top"]]
    lam = nodes.get("Lambda") or {}
    radius = float(top.get("barrier_radius", 3.0))
    alpha = float(lam.get("alpha", 0.758))
    phi_rad = float(lam.get("phi", -math.radians(6.5)))
    return {
        "source": "PhysRevLett.131.031901 supplementary material A, Eqs. (1)-(3),(8)-(10)",
        "implementation": "direct_paper_formulas",
        "chain": spec["name"],
        "input_keys": list(spec["input_keys"]),
        "input_layout": "E,x,y,z",
        "units": "GeV",
        "cache_axes": ["wave", "event", "pbar", "p", "delta_mu"],
        "component_shape": [2, 2, 2],
        "flattened": False,
        "spin_basis": "paper_eq_2_helicities_with_common_plane_normal",
        "paper_errata_applied": [
            "Eq. (3): common decay-plane normal y_psi = y_Lambda = unit(p_pbar x p_Lambda) = unit(p_psi x p_pbar)",
            "Eq. (1): bra-alignment Wigner d_{final,primed}(+-zeta) = d_{primed,final}(-+zeta) per Ref. [2]",
            "Eq. (1) K* chain: SU(2) 2*pi rotation sign (-1)^(2*j_pbar) = -1 per Ref. [2]",
        ],
        "axes": [
            {"particle": "pbar", "slots": [-0.5, 0.5]},
            {"particle": "p", "slots": [-0.5, 0.5]},
            {"quantity": "delta_mu", "slots": [-1, 1]},
        ],
        "channels": [n for (n, _l, _s, _f) in channels],
        "angular_normalization": "sqrt((2j+1)/(4pi))",
        "hyperon": {
            "alpha": alpha,
            "phi_degrees": math.degrees(phi_rad),
            "normalization": "sum_abs_H_squared=1",
        },
        "muon_analyser_direction": "mum",
        "delta_mu_zero_coupling": False,
        "barrier_radius_GeV_inverse": radius,
        "barrier_normalization": "q^l/sqrt(P_l(q^2*d^2)); fixed q0 constants absorbed into LS",
        "lineshape_included": False,
        "fitted_coefficients_included": False,
        "external_spin_sum_performed": False,
    }


CHAIN_META = {
    "kind": "open_spin",
    "layout": "E,x,y,z",
    "output_mode": "raw",
    "default_suffix": "_paper.npy",
    "spin_metadata": spin_metadata,
    "kwargs_from_chain": channel_kwargs,
}
