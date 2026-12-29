#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给**一份** per-case 实现计时：`L` / `grad` / `hessp` / 一步。

只回答"这份实现的绝对数是多少"—— 换实现时用它对比前后两版。
数据与拟合驱动一样作为 jit 的参数传入（单设备）。

判据只有一条：**打印出来的 `L` 必须与上一版相同**（同一份数据、同一组参数）。
所以脚本会同时打印 `L`，前后两版对得上才说明"只是变快了，没有改数学"。

    docker run --rm --gpus all -v $PWD:/work -w /work jax-fit:latest \
        /opt/env/bin/python -m agent.likelihood.verify.bench_one --case <cases>/psi_phif_4k_prod \
        --n-data 10000 --n-mc 1200000 --label "regen(2 槽)"
"""
from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as onp                                              # noqa: E402
import jax                                                       # noqa: E402
import jax.numpy as jnp                                          # noqa: E402
from jax import grad, jit, jvp                                   # noqa: E402

jax.config.update("jax_enable_x64", True)


from agent.likelihood import paths as _paths                     # noqa: E402


def timeit(fn, args, reps, warmup=3):
    f = jit(fn)
    out = f(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        jax.block_until_ready(f(*args))
    t0 = time.perf_counter()
    for _ in range(reps):
        out = f(*args)
    jax.block_until_ready(out)
    return 1e3 * (time.perf_counter() - t0) / reps, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", required=True,
                    help="case 目录，或 case 名（配 --cases-root / PWA_CASES_ROOT）")
    ap.add_argument("--cases-root", default="")
    ap.add_argument("--impl", default="",
                    help="默认 cases/<case>/likelihood.py")
    ap.add_argument("--basis", default="cartesian")
    ap.add_argument("--n-data", type=int, default=10000)
    ap.add_argument("--n-mc", type=int, default=1200000)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)

    case_dir = _paths.case_dir_of(args.case, args.cases_root)
    path = args.impl or os.path.join(case_dir, "likelihood.py")
    from agent.likelihood.fit import impl_roles, load_impl, role_sizes
    impl = load_impl(path)
    raw = impl.load_data(case_dir, args.basis, args.n_data, args.n_mc)
    sizes = role_sizes(raw, roles=impl_roles(impl))
    n_d_tot = sizes.get("data_", sum(v for k, v in sizes.items() if "data_" in k))
    n_m_tot = sizes.get("mc_", sum(v for k, v in sizes.items() if "mc_" in k))
    data = jax.device_put(raw)
    x0 = jnp.asarray(impl.initial_args(case_dir, args.basis))
    v = jnp.asarray(onp.random.default_rng(0).standard_normal(x0.size) * 1e-3)

    L = impl.likelihood
    gL = grad(L)

    def hp(x, d):
        return jvp(lambda y: gL(y, d), (x,), (v,))[1]

    t_l, o = timeit(L, (x0, data), args.reps)
    t_g, _ = timeit(gL, (x0, data), args.reps)
    t_h, _ = timeit(hp, (x0, data), args.reps)
    print("%-18s n_data=%-7d n_mc=%-8d n_free=%-3d L=%-20.10f "
          "L=%7.3f grad=%7.3f hessp=%7.3f step=%7.3f ms"
          % (args.label or os.path.basename(path), n_d_tot,
             n_m_tot, x0.size, float(o), t_l, t_g, t_h, t_l + t_g + t_h))
    print("IMPL=%s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
