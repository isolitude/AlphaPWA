# AlphaPWA Agent Skills

This directory contains reusable Agent Skills distributed with AlphaPWA.

## Available Skills

### `pwa-likelihood` (`skills/pwa-likelihood/`)

End-to-end guide and operational checklist for AlphaPWA partial wave analysis pipelines:

- Decay-channel selection, TOML `spec` & `case.toml` authoring
- Building tensor caches & normalized parameter tables (`agent.likelihood.build.case`)
- Writing or agent-generating per-case `likelihood.py` and verifying with `verify_impl`
- Gram ($M$-matrix) + data pre-fusion acceleration when all lineshape parameters are fixed
- Single-GPU, multi-GPU, and multi-node (InfiniBand/RoCE & pure Ethernet) JAX fitting (`agent.likelihood.fit`)
- Numerical parity checks against `tf-pwa`

## Installation

### Antigravity (project-level)

Symlink (or copy) the skill directory into `.agents/skills/`:

```bash
mkdir -p .agents/skills
ln -s ../../skills/pwa-likelihood .agents/skills/pwa-likelihood
```

### Antigravity (global user-level)

```bash
mkdir -p ~/.gemini/config/skills
ln -s /abs/path/to/AlphaPWA/skills/pwa-likelihood ~/.gemini/config/skills/pwa-likelihood
```

### Other Agent Harnesses

Copy `skills/pwa-likelihood/` (which follows the standard `SKILL.md` + `references/*.md` layout) into your agent client's skills discovery directory.
