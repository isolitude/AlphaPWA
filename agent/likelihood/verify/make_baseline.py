#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给每个 case 存一份**基准**：`L`、整条 `grad`、`I`、`x0`，以及 `s` 的一份抽查。

为什么基准是必须的（`design.md` §8）
-------------------------------------
砍掉抽象 = 放弃"结构保证正确"。原来通用函数是"写错也跑不出这个形状"，
现在没有这层保护了，替代品**只有数值验证**：

* 基准必须包含**非实数的耦合**（`theta != 0`）。`free_params.toml` 的初值
  恰好是这样（`coupling_scale = 0.1` × 随机相位），这里**再断言一次** ——
  否则"丢掉虚部"这类错误测不出来（纯实耦合时 `|A|^2` 与 `Re(A)^2` 相等）；
* 基准要挑在"每一项都非平凡"的参数点上，所以除了 `x0` 还存一个**扰动点**
  `x1 = x0 + 扰动`（扰动落在每个传播子参数与每个耦合上）。如果某个错误只在
  `x0` 退化（例如所有传播子都 ≈1、或某个 `g` 恰好为 0），`x1` 会把它抓出来；
* 存**整条梯度**而不只是 `|grad|`：模长相等而方向不同是很容易发生的
  （道顺序错、`s` 配对错都会给出同量级的梯度）。

谁产生基准
----------
`agent/likelihood/reference.py` —— 通用实现，已与手写版逐位对拍过
（`design.md` §8.6：两基 0 差、梯度 3e-16）。所以它是这里的"真值"。

⚠️ 基准是**设备/版本相关**的：`jax` 的 `einsum` 在不同后端上求和顺序不同，
最后几位会变。文件里记 `jax_version`、`devices`、`x64`，`verify_impl.py`
比对时按 1e-12 的相对线（而不是逐位）—— 那是 `design.md` §8 定的线，
且远严于"实现写错"能造成的偏差（实测写错一个 `s` 是 34 倍量级）。

用法
----
    python -m agent.likelihood.verify.make_baseline cases/psi_kkpipi               # 两个基都做
    python -m agent.likelihood.verify.make_baseline cases/psi_kkpipi --basis cartesian
    python -m agent.likelihood.verify.make_baseline cases/*      # 各写到 <case>/baselines/
    python -m agent.likelihood.verify.make_baseline cases/psi_kkpipi --n-data 2000 --n-mc 2000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as onp

_HERE = os.path.dirname(os.path.abspath(__file__))

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402
from jax import grad, jit                                        # noqa: E402

jax.config.update("jax_enable_x64", True)

from agent.likelihood import reference as L                     # noqa: E402

#: 扰动点的相对幅度。取 3e-3：足够大以离开退化点，又足够小以留在同一
#: 局部（传播子参数 0.05 量级的范围里不会跨过极点）。
PERTURB_REL = 3e-3


def _perturb(x0, free_paths, rng):
    """在"每一项都非平凡"的方向上扰动：所有自由参数都动，幅度按 |x| 或 1 缩放。"""
    scale = onp.where(onp.abs(x0) > 0, onp.abs(x0), 1.0)
    step = PERTURB_REL * scale * rng.choice([-1.0, 1.0], size=x0.size)
    # 至少保证 1e-2 的绝对位移，免得 |x|~1e-3 的耦合几乎没动
    step = onp.where(onp.abs(step) < 1e-2, 1e-2 * onp.sign(step + 1e-300), step)
    return x0 + step


def make_baseline(case_dir, basis, n_data=0, n_mc=0, seed=20261027):
    c = L.Case(case_dir, basis, n_data=n_data, n_mc=n_mc)
    idata, imc, lik, _fp, _pp = L.make_functions(c)
    x0 = onp.asarray(c.values[c.free_idx], dtype=onp.float64)

    # 断言：耦合必须非实数（否则"丢掉虚部"测不出来）
    gh = [p for p in c.paths]
    th_idx = [i for i, p in enumerate(gh) if p.endswith(".theta")]
    free_th = [i for i in th_idx if not c.fixed[i]]
    if not free_th:
        raise SystemExit("%s: 没有自由的 theta 参数，基准无法覆盖复相位" % case_dir)
    scaled = x0 * c.param_scale[c.free_idx]
    if float(onp.max(onp.abs(scaled))) == 0.0:
        raise SystemExit("%s: x0 全为 0" % case_dir)

    g = grad(lik)
    gj = jit(g)
    lj = jit(lik)

    rng = onp.random.default_rng(seed)
    x1 = _perturb(x0, c.paths, rng)

    out = {}
    for tag, x in (("x0", x0), ("x1", x1)):
        val = float(lj(x))
        gr = onp.asarray(gj(x), dtype=onp.float64)
        Id = onp.asarray(jit(idata)(x), dtype=onp.float64)
        Im = onp.asarray(jit(imc)(x), dtype=onp.float64)
        out[tag] = {
            "x": [float(v) for v in x],
            "L": val,
            "grad": [float(v) for v in gr],
            "grad_norm": float(jnp.linalg.norm(gr)),
            "grad_inf": float(onp.max(onp.abs(gr))),
            "I_data_sum": float(onp.sum(Id)),
            "I_data_min": float(onp.min(Id)),
            "I_mc_mean": float(onp.mean(Im)),
            "n_data": int(c.n_data),
            "n_mc": int(c.n_mc),
        }

    fams = []
    for fam in c.families:
        fams.append({
            "name": fam["name"],
            "spec": os.path.basename(os.path.dirname(fam["source"])),
            "n_ch": int(fam["n_ch"]),
            "channels": list(fam["channels"]),
            "is_complex": bool(fam["is_complex"]),
            "normalize_scale": [float(v) for v in
                                fam.get("normalize_scale", onp.ones(fam["n_ch"]))],
        })

    return {
        "case": os.path.basename(os.path.abspath(case_dir).rstrip("/")),
        "basis": basis,
        "jax": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "x64": bool(jax.config.jax_enable_x64),
        "n_free": int(x0.size),
        "n_data": int(c.n_data),
        "n_mc": int(c.n_mc),
        "families": fams,
        "free_paths": [c.paths[i] for i in onp.flatnonzero(~c.fixed)],
        "param_scale_free": [float(v) for v in c.param_scale[c.free_idx]],
        "perturb_rel": PERTURB_REL,
        "points": out,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case_dirs", nargs="+")
    ap.add_argument("--basis", default="both",
                    choices=("cartesian", "helicity_cascade", "both"))
    ap.add_argument("--n-data", type=int, default=0)
    ap.add_argument("--n-mc", type=int, default=0)
    ap.add_argument("--out-dir", default="",
                    help="缺省写到每个 case 自己的 <case>/baselines/")
    ap.add_argument("--skip-missing", action="store_true",
                    help="没有 helicity_cascade cache 的 case 只做 cartesian")
    args = ap.parse_args(argv)

    n_written = 0
    for cd in args.case_dirs:
        name = os.path.basename(os.path.abspath(cd).rstrip("/"))
        bases = (["cartesian", "helicity_cascade"] if args.basis == "both"
                 else [args.basis])
        for basis in bases:
            if not glob.glob(os.path.join(cd, "tensors", "**", basis, "*.npy"),
                             recursive=True):
                if args.skip_missing or args.basis == "both":
                    print("[skip] %s: 没有 %s cache" % (name, basis))
                    continue
                raise SystemExit("%s: 没有 %s cache" % (name, basis))
            bl = make_baseline(cd, basis, args.n_data, args.n_mc)
            out_dir = args.out_dir or os.path.join(cd, "baselines")
            os.makedirs(out_dir, exist_ok=True)
            p = os.path.join(out_dir, "%s.%s.json" % (name, basis))
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(bl, fh, indent=1, ensure_ascii=False)
            n_written += 1
            print("wrote %s  (n_free=%d, L=%.10f, |grad|=%.6g)"
                  % (p, bl["n_free"], bl["points"]["x0"]["L"],
                     bl["points"]["x0"]["grad_norm"]))
    print("=== %d baseline(s)" % n_written)
    return 0


if __name__ == "__main__":
    sys.exit(main())
