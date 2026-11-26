# AlphaPWA — Agentic Partial Wave Analysis Framework

AlphaPWA is a modular partial wave analysis (PWA) framework combining deterministic decay-topology & Lorentz/helicity tensor code generation, per-case JAX likelihood synthesis and numerical verification, distributed single/multi-GPU and multi-node fitting, and agent skills/plugins.

> 中文概览与教程见 [documentation/README_CN.md](documentation/README_CN.md) 与 [documentation/Tutorial_CN.md](documentation/Tutorial_CN.md)（English tutorial: [documentation/Tutorial_EN.md](documentation/Tutorial_EN.md)）。

## Core Capabilities

1. **Tensor Cache Code Generation (`agent/tensor/`)**
   - Declarative TOML decay specs (`[chain]`, `[input]`, `[particles.*]`, `[[channel]]`, `[[basis]]`) with automatic parity & angular-momentum `(l, s)` validation.
   - Emits standalone NumPy/JAX cache generators across `cartesian` (covariant tensors), `helicity`, `helicity_cascade` (arbitrary decay depth, per-node `(l, s)`, Chung $W^n$, half-integer Jacob–Wick `open_spin`), `omega`, and `radiative` formalisms.
2. **Likelihood Build, Generation & Verification (`agent/likelihood/`)**
   - Deterministic case builder (`agent.likelihood.build.case`) converting `case.toml` + specs + 4-momenta into normalized parameter tables (`free_params.toml`, `fit_start.<basis>.toml`) and tensor caches.
   - Generic agent pipeline engine (`agent.cli`, `agent.engine`) and deterministic prompt materials (`agent.likelihood.gen`) to generate explicit per-case JAX `likelihood.py` files (plus optional Gram $M$-matrix pre-fusion acceleration when all lineshapes are fixed).
   - Independent reference implementation (`agent.likelihood.reference`) and 60-check verification harness (`agent.likelihood.verify.verify_impl`) asserting value, full gradient vector, finite differences, gauge zero-directions, static rules, and 2-device sharding parity.
3. **Distributed JAX + SciPy Fitting (`agent/likelihood/fit.py`)**
   - Event-axis `NamedSharding` across single GPU, multi-GPU single-node, and multi-process multi-node clusters with chief-only SciPy `Newton-CG` + JAX Hessian-vector products (`jax.jvp`).
   - Multi-node Docker/NCCL deployment utilities in [`docker/`](docker/README.md).
4. **Agent Skills & Remote Plugins (`skills/`, `plugins/`)**
   - [`skills/pwa-likelihood/`](skills/pwa-likelihood/SKILL.md): end-to-end PWA likelihood, Gram acceleration, multi-GPU/Ethernet debugging, and `tf-pwa` parity skill.
   - [`plugins/agy-remote/`](plugins/agy-remote/plugin.json): project-bound SSH/SFTP remote GPU execution MCP plugin (`dsh-remote` planned alongside it under `plugins/`).

## Installation

### 1. Code-generator / TOML tools (lightweight)

```bash
pip install -e .
# or: pip install -r requirements.txt
```

Requires Python 3.11+. The generator (`openai`, `python-dotenv`, `toml`) and `agent.tensor` NumPy fallback (`pip install -e ".[tensor]"`) run without JAX.

### 2. Physics / JAX runtime (for cache generation & fitting)

```bash
pip install -e ".[runtime]"
```

Configure your CUDA-enabled `jax[cuda12]` / `jax[cuda13]` environment (or use the container setup in [`docker/README.md`](docker/README.md)).

### 3. LLM API configuration (for `agent.cli` stages)

`agent/` uses any OpenAI-compatible chat completions endpoint:

```bash
export EASYTRANS_API_KEY="your_api_key_here"
# optional overrides
export EASYTRANS_BASE_URL="https://api.easytransnote.com/v1"
export EASYTRANS_MODEL="gemini-2.5-pro"
```

## Quickstart

All commands below assume the repository root (`AlphaPWA/`) as the working directory.

### Tensor cache generation (`analyses/tensor_examples`)

```bash
# Inspect and validate a decay spec
python -m agent.tensor show analyses/tensor_examples/specs/ex3_rhopi.toml
python -m agent.tensor check analyses/tensor_examples/specs/ex3_b1pi.toml

# Generate synthetic 4-momenta and emit standalone tensor scripts
python analyses/tensor_examples/data/make_momenta.py \
    --out analyses/tensor_examples/data/ex3_phipipi.npz --n 2000 --seed 7
python -m agent.tensor emit analyses/tensor_examples/specs/ex3_rhopi.toml
```

See [analyses/tensor_examples/README.md](analyses/tensor_examples/README.md) and [documentation/tensor_cache_generation.md](documentation/tensor_cache_generation.md).

### End-to-end likelihood & fit (`analyses/fit_examples`)

Binary `.npz` / `.npy` caches are excluded from git; rebuild a case locally before verifying or fitting:

```bash
C=analyses/fit_examples/cases/psi_kkpipi

# 1. Build 4-momenta / tensor caches / parameter tables / fit_start
python -m agent.likelihood.build.case build $C

# 2. (Optional) Regenerate per-case likelihood.py with the agent pipeline
python -m agent.likelihood.gen.build_materials \
    --cases-root analyses/fit_examples/cases \
    --out-dir analyses/fit_examples/gen_llm/fragments
python -m agent.cli --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml --check-only
python -m agent.cli --workdir analyses/fit_examples \
    --config gen_llm/llm_config_likelihood.toml --stage generate_psi_kkpipi

# 3. Verify likelihood against baselines, finite differences & 2-device sharding
python -m agent.likelihood.verify.verify_impl $C/likelihood.py $C

# 4. Run fit (single GPU / multi-GPU)
python -m agent.likelihood.fit $C --basis cartesian --maxiter 200
```

See [analyses/fit_examples/README.md](analyses/fit_examples/README.md).

### Multi-node Docker fit

```bash
./docker/run_fit_multinode.sh --workdir <analysis_dir> --config <node_config.toml>
```

See [docker/README.md](docker/README.md) for single/multi-node setup, InfiniBand/RoCE vs. pure Ethernet configuration, and cluster testing.

### Installing Skills & Plugins

- **Skills**: see [skills/README.md](skills/README.md) for linking or copying `skills/pwa-likelihood` into `.agents/skills/` or global agent config.
- **Plugins**: see [plugins/README.md](plugins/README.md) for setting up `plugins/agy-remote` (`npm ci` + `.agents/plugins/` registration + `.dsh/config.yml`).

## Repository Layout

```text
AlphaPWA/
├── agent/                  Core framework & importable Python package
│   ├── cli.py / engine.py  Staged python/llm/agent pipeline runner
│   ├── tensor/             TOML spec validator, covariant/helicity/open-spin kernels & emitter
│   └── likelihood/         Case builder, formula library, prompt materials, verifiers & JAX fit driver
├── analyses/
│   ├── tensor_examples/    Decay-chain TOML specs, chain docs & synthetic momentum generators
│   └── fit_examples/       Six self-contained PWA fit cases & LLM likelihood pipeline config
├── docker/                 JAX + NCCL Dockerfile and multi-node fit/test orchestration scripts
├── documentation/          User manuals & tutorials (CN/EN) and tensor generation guide
├── plugins/                Agent remote plugins (agy-remote; dsh-remote planned)
└── skills/                 Agent skills (pwa-likelihood)
```

## Documentation

- [documentation/README_CN.md](documentation/README_CN.md) — 中文概览与文档导航
- [documentation/Tutorial_EN.md](documentation/Tutorial_EN.md) / [documentation/Tutorial_CN.md](documentation/Tutorial_CN.md) — End-to-end tutorials
- [documentation/tensor_cache_generation.md](documentation/tensor_cache_generation.md) — `agent/tensor/` design and usage
- [agent/tensor/HELICITY_SPIN.md](agent/tensor/HELICITY_SPIN.md) — Half-integer `jacob_wick` open-spin formalism
- [analyses/tensor_examples/README.md](analyses/tensor_examples/README.md) — Tensor example catalog
- [analyses/fit_examples/README.md](analyses/fit_examples/README.md) — Likelihood & fitting examples
- [docker/README.md](docker/README.md) — Single/multi-node JAX Docker deployment
- [skills/README.md](skills/README.md) & [plugins/README.md](plugins/README.md) — Agent skill & plugin setup

## License

[MIT](LICENSE)

## Contact

- GitHub Issues: https://github.com/isolitude/AlphaPWA/issues
