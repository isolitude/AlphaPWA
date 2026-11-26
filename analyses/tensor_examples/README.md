# `tensor_examples` — Decay-Chain Specs & Tensor Generation Examples

This directory collects representative decay-chain TOML specifications, synthetic phase-space 4-momentum generators, and automatically generated chain documentation demonstrating [`agent/tensor/`](../../agent/tensor/).

## Covered Decay Specs

| Example / Spec | Process | Final State | Channels | Supported Bases |
|---|---|---:|---:|---|
| `ex1_pipipi0_rho{,3,5}.toml` | $\psi\to\rho_{1,3,5}\pi^0\to(\pi^+\pi^-)\pi^0$ | 3 | 3 each | `cartesian`, `helicity`, `helicity_cascade` |
| `ex2_kkpi0_{rho,kstar,kstar3,kstar5}.toml` | $\psi\to (K\bar K / K^*\pi)\to K^+K^-\pi^0$ | 3 | 1 / 2 / 2 / 2 | `cartesian`, `helicity`, `helicity_cascade` |
| `ex3_rhopi.toml`, `ex3_b1pi.toml` | $\psi\to(\rho' / b_1)\pi\to(\phi\pi)\pi$ | 4 | 2 + 8 | `cartesian`, `helicity`, `helicity_cascade` |
| `ex4_omega_kk.toml` | $\psi\to\omega K^+K^-\to(\pi^+\pi^-\pi^0)K^+K^-$ | 5 | 7 | `cartesian`, `helicity` (3-body $\omega$ node) |
| `ex5_kst{0,2,5}.toml` | $\psi\to K^*_{0,2,5}\pi\to(\phi\pi)\pi$ | 4 | 2 / 8 / 2 | `cartesian`, `helicity`, `helicity_cascade` |
| `ex6_phi4pi_{ss,rr,f2s}.toml` | $\psi\to\phi f_J\to(K^+K^-)(4\pi)$ | 6 | 14 / 14 / 20 | `cartesian`, `helicity`, `helicity_cascade` |
| `ex7_radiative_f{0,2}.toml` | $\psi\to\gamma f_{0,2}\to\gamma\pi^+\pi^-$ | 3 | 1 + 3 | `radiative_covariant`, `radiative_cascade` |
| `ex9_b_jpsi_lambda_pbar.toml` | $B^-\to J/\psi\Lambda\bar p$ (3-wave demo) | 5 | 3 | `helicity_cascade` (`jacob_wick`) |
| `ex10_b_jpsi_lambda_pbar_{nr_lambdapbar,nr_jpsipbar,pcs}.toml` | $B^-\to J/\psi\Lambda\bar p$ (9 nominal LS waves) | 5 | 6 / 2 / 1 | `helicity_cascade` (`jacob_wick`), `open_spin` (`covariant`) |

Core framework specs (`phif0.toml`, `phif2.toml`, `rhof2_generic.toml`) live in [`agent/tensor/specs/`](../../agent/tensor/specs/).

## Quickstart

Run all commands from the repository root (`AlphaPWA/`):

```bash
# 1. Inspect and validate a spec
python -m agent.tensor show  analyses/tensor_examples/specs/ex3_rhopi.toml
python -m agent.tensor check analyses/tensor_examples/specs/ex3_b1pi.toml

# 2. Generate synthetic 4-momenta (with conservation & on-shell self-checks)
python analyses/tensor_examples/data/make_momenta.py \
    --out analyses/tensor_examples/data/ex3_phipipi.npz --n 2000 --seed 7

# 3. Emit standalone NumPy/JAX scripts (output goes to analyses/tensor_examples/generated/)
python -m agent.tensor emit analyses/tensor_examples/specs/ex3_rhopi.toml

# 4. Run an emitted script (set TENSOR_BACKEND=numpy to force NumPy without JAX)
TENSOR_BACKEND=numpy python analyses/tensor_examples/generated/ex3_rhopi/gen_tensor_ex3_rhopi_covariant.py \
    --momenta analyses/tensor_examples/data/ex3_phipipi.npz \
    --out analyses/tensor_examples/out/ex3_rhopi --n 500
```

Other synthetic momentum generators in `data/`:
- `make_threebody.py` (Examples 1 & 2)
- `make_omega5.py` (Example 4)
- `make_phi4pi.py` (Example 6)
- `make_radiative.py` (Example 7)
- `make_eta_pi_pi.py` ($\psi\to\gamma\eta\pi^+\pi^-$ radiative kinematics)

## Formalism Summary

- **`cartesian` / `helicity`** (`kernel = "covariant"` / `"helicity"`): Uses handwritten channel functions under `agent/tensor/chains/<chain>/<channel>.py`, inlined into standalone scripts by `agent/tensor/emitter.py`.
- **`helicity_cascade`** (`kernel = "helicity_cascade"`): General arbitrary-depth binary cascade supporting per-node `(l, s)` waves (`[[channel]].ls`), spectator swaps (`[[channel]].tree`), Chung $W^n$ factors (`wn = true`), and half-integer open-spin cascades (`formalism = "jacob_wick"`).
- **`omega`** (`kernel = "omega"`): Legacy depth-$\le 2$ cascade kernel requiring all channels to share a single base tree (validated automatically by `spec.py`).
- **`radiative_covariant` / `radiative_cascade`**: Rank-2 radiative decay caches ($2\times 2$ photon/$\psi$ transverse helicities or $3\times 3$ spatial covariant blocks).

## Directory Layout

```text
analyses/tensor_examples/
├── README.md        This file
├── specs/           TOML decay-chain specifications
├── data/            Synthetic 4-momentum generator scripts (make_*.py)
├── chains/          Chain documentation (generated from specs/ + chains/notes/)
└── tfpwa/           Reference tf-pwa YAML configs & open-spin LS cache notes (ex9/ex10)
```

## Chain Documentation & Half-Integer Open-Spin Notes

- Per-chain auto-generated specs and notes: [`chains/README.md`](chains/README.md) (regenerate/check via `python analyses/tensor_examples/chains/gen_chain_docs.py [--check]`).
- Half-integer `B- -> J/psi Lambda pbar` open-spin nominal LS caches (`ex9` / `ex10`): [`tfpwa/NOMINAL_LS_CACHE.md`](tfpwa/NOMINAL_LS_CACHE.md) and [`agent/tensor/HELICITY_SPIN.md`](../../agent/tensor/HELICITY_SPIN.md).
- Framework design & usage: [`documentation/tensor_cache_generation.md`](../../documentation/tensor_cache_generation.md).
