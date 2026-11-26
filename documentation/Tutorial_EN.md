# AlphaPWA Quickstart Tutorial (English)

This tutorial walks through installing **AlphaPWA**, validating decay-chain specifications and emitting tensor-cache builders, preparing likelihood fit cases, verifying likelihood values and gradients against baselines, and running single- or multi-node JAX fits.

---

## 1. Installation & Environment Setup

AlphaPWA targets Python `>= 3.11`. Use a local virtual environment or the provided JAX CUDA container setup (see [../docker/README.md](../docker/README.md)).

```bash
git clone https://github.com/isolitude/AlphaPWA.git
cd AlphaPWA

# Install package in editable mode
pip install -e .

# Or install core dependencies and set PYTHONPATH
pip install -r requirements.txt
export PYTHONPATH="$PWD"
```

> Deterministic workflows—spec checking, tensor script emission, case building, baseline verification, and JAX fitting—run **offline with no LLM API keys**. To run the LLM agent pipeline (`python -m agent.cli`), configure your OpenAI-compatible credentials (e.g., `EASYTRANS_API_KEY`).

### Optional Agent Skills & Remote Plugins

- **Skills**: Link or copy `skills/pwa-likelihood` into your agent workspace skill directory (see [../skills/README.md](../skills/README.md)).
- **Plugins**: Build and configure `plugins/agy-remote` if dispatching remote SSH/SFTP GPU jobs (see [../plugins/README.md](../plugins/README.md)).

---

## 2. Step 1: Validate Decay Specs & Emit Tensor Builders

`analyses/tensor_examples/specs/` provides validated TOML decay specs spanning 3-body, 4-body, 6-body, and radiative chains. Using `agent/tensor/specs/phif2.toml` or `ex5_kst2.toml`:

```bash
# Inspect decay topology, quantum numbers, and channel table
python -m agent.tensor show analyses/tensor_examples/specs/ex5_kst2.toml

# Validate topology, spin-parity conservation, and [[basis]] rules
python -m agent.tensor check analyses/tensor_examples/specs/ex5_kst2.toml

# Emit self-contained tensor generation scripts (no runtime dependency on agent.tensor)
python -m agent.tensor emit analyses/tensor_examples/specs/phif2.toml --out-dir /tmp/gen_phif2

# List registered bases and handwritten channel libraries
python -m agent.tensor bases
python -m agent.tensor chains
```

For backend toggles (`TENSOR_BACKEND=jax|numpy|auto`), `EPS_A` conventions, and multi-basis details, see [tensor_cache_generation.md](tensor_cache_generation.md).

---

## 3. Step 2: Build Case Inputs & Tensor Caches

`analyses/fit_examples/` contains 6 self-contained single-decay fit cases (`psi_pipipi0`, `psi_kkpi0`, `psi_kkpipi`, `psi_omega_kk`, `psi_phi4pi`, `psi_phif_4k`). Large `.npz`/`.npy` momentum and tensor files are excluded from the repository to keep it lightweight.

Generate momenta, tensor caches, initial parameter tables, and start vectors for a case using:

```bash
# Inspect available build flags
python -m agent.likelihood.build.case --help

# Build all assets for a case (e.g., psi_phif_4k)
python -m agent.likelihood.build.case build analyses/fit_examples/cases/psi_phif_4k
```

Use `--only {specs,momenta,tensors,params,start,calibrate,readme}` and `--force` to regenerate specific build stages.

---

## 4. Step 3: Generate / Audit Per-Case `likelihood.py`

Each fit case stores an explicit, physics-auditable `likelihood.py`. You can regenerate prompts deterministically and run the LLM generation pipeline with:

```bash
# 1) Render deterministic briefs and prompts from case.toml + specs
python -m agent.likelihood.gen.build_materials \
    --cases-root analyses/fit_examples/cases \
    --out-dir analyses/fit_examples/gen_llm/fragments

# 2) Run static configuration checks for the agent pipeline
python -m agent.cli \
    --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml \
    --check-only

# 3) Run the generation pipeline (requires valid LLM API credentials)
python -m agent.cli \
    --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml
```

---

## 5. Step 4: Verify Propagators, Likelihood Values & Gradients

Before launching production fits, verify the analytical lineshapes and check `likelihood.py` against reference baselines (value, full `jax.grad`, fixed-parameter handling, and 2-device sharding parity at `< 1e-12`):

```bash
# Verify analytical lineshapes and complex-number helpers
python -m agent.likelihood.verify.verify_propagators
python -m agent.likelihood.verify.verify_dplex

# Verify a case likelihood implementation
python -m agent.likelihood.verify.verify_impl \
    analyses/fit_examples/cases/psi_phif_4k/likelihood.py \
    analyses/fit_examples/cases/psi_phif_4k \
    --basis cartesian
```

---

## 6. Step 5: Run JAX Fits & Multi-Node Distribution

Once tensor caches and `likelihood.py` pass checks, run maximum-likelihood optimization with the shared fitter (supporting single-GPU, multi-GPU sharding, and multi-node JAX):

```bash
# Pre-flight evaluation and sharding check
python -m agent.likelihood.fit \
    analyses/fit_examples/cases/psi_phif_4k \
    --basis cartesian \
    --check-only

# Run maximum-likelihood optimization
python -m agent.likelihood.fit \
    analyses/fit_examples/cases/psi_phif_4k \
    --basis cartesian \
    --n-data 20000 \
    --n-mc 100000
```

For multi-node container deployment over RoCE/InfiniBand or pure Ethernet, see [../docker/README.md](../docker/README.md).
