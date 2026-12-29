#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""per-case likelihood 的共享拟合驱动：单卡、单机多卡、多进程多节点同一份代码。

likelihood 侧**不知道**设备和进程：

    impl.load_data(case_dir, basis, n_data, n_mc) -> dict[str, numpy.ndarray]
    impl.initial_args(case_dir, basis)           -> numpy.ndarray（自由参数）
    impl.likelihood(args, data)                  -> 标量

数据作为 jit 的**参数**传入（不是闭包常量），所以 `NamedSharding` 才真正生效，
对事例轴的 `sum/mean` 由 XLA 编成跨设备 all-reduce。闭包捕获的分片数组在
jax 0.11 上不会分片执行（实测没有 all-reduce），这就是契约要求
`likelihood(args, data)` 而不是 `make_functions(case)` 的原因。

分片规则（`place_data`）
-----------------------
* 缺省键前缀 `data_` / `mc_` / `truth_`（或由实现声明 `impl.ROLES`，如双道联合拟合
  的 `("m1_data_", "m1_mc_", "m2_data_", "m2_mc_")`）标识逐事例数组。同一前缀下
  所有数组共有的那个轴长度就是该 role 的事例数，沿那一轴分片；
* 事例数不能被设备数整除时**整份复制**（只多占显存，数值不变）；
* 其余键（归一化因子、先验）复制到每张卡。

分片只改变数据放在哪，不改变数值；`--check-shard`（多卡单进程时默认开）
在拟合前把分片结果与单卡结果对拍，对不上就拒绝拟合。

多进程（`JAX_NUM_PROCESSES > 1`）
--------------------------------
只在 chief（process 0）上跑 `scipy.optimize.minimize`。其它进程循环接收 chief
广播的请求（objective / gradient / hessp / stop）并执行同样的 JAX 计算，
collectives 两端严格一一对应，Newton-CG 的 CG 子迭代次数怎么变都不会死锁。
分布式环境变量：JAX_COORDINATOR_ADDRESS / JAX_NUM_PROCESSES /
JAX_PROCESS_ID。

用法（cwd = 仓库根）
------------------
    python -m agent.likelihood.fit <case_dir> --basis cartesian
    python -m agent.likelihood.fit <case_dir> --n-data 10000 --n-mc 1200000 --maxiter 200
    python -m agent.likelihood.fit <case_dir> --check-only          # 只做分片对拍与一次求值

    # 在 CPU 上模拟 2 卡（验证分片逻辑用）
    XLA_FLAGS=--xla_force_host_platform_device_count=2 JAX_PLATFORMS=cpu \\
        python -m agent.likelihood.fit <case_dir> --check-only
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as onp                                              # noqa: E402

ROLES = ("data_", "mc_", "truth_")

OP_STOP = 0
OP_OBJECTIVE = 1
OP_GRADIENT = 2
OP_HESSIAN_PRODUCT = 3

#: 接受 hessp 的 SciPy 方法；其余方法不传 hessp（传了会告警）
_HESSP_METHODS = {"newton-cg", "trust-ncg", "trust-krylov", "trust-constr"}


# ------------------------------------------------------------------ 加载
def load_impl(path):
    """按文件路径 import 一份 per-case likelihood。"""
    name = "_pwa_impl_%s" % os.path.basename(os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    for fn in ("load_data", "initial_args", "likelihood"):
        if not callable(getattr(mod, fn, None)):
            raise SystemExit("%s 缺 %s()（契约见 likelihood_requirements.md §1）"
                             % (path, fn))
    return mod


def free_paths(case_dir, basis):
    """`fit_start.<basis>.toml` 里自由参数的路径（只用于给结果起名）。"""
    import tomllib
    p = os.path.join(case_dir, "params", "fit_start.%s.toml" % basis)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as fh:
        return [r["path"] for r in tomllib.load(fh)["free"]]


# ------------------------------------------------------------------ 分片
def impl_roles(impl):
    """取实现自定义的逐事例前缀元组 `impl.ROLES`（缺省回退到标准 `ROLES`）。"""
    roles = getattr(impl, "ROLES", None)
    return tuple(roles) if roles else ROLES


def role_sizes(data, roles=ROLES):
    """每个 role 的事例数 = 同一前缀下所有数组**共有**的轴长度（取最大的那个）。"""
    sizes = {}
    for role in roles:
        shapes = [onp.shape(v) for k, v in data.items() if k.startswith(role)]
        if not shapes:
            continue
        common = set(shapes[0])
        for s in shapes[1:]:
            common &= set(s)
        if not common:
            raise SystemExit(
                "%s* 的数组没有共同的事例轴长度：%s —— load_data 切段不一致"
                % (role, sorted({tuple(s) for s in shapes})))
        sizes[role] = max(common)
    return sizes


def place_data(data, mesh, roles=ROLES):
    """把 numpy 的 data dict 放到 mesh 上：逐事例数组沿事例轴分片，其余复制。

    返回 `(placed, plan)`；`plan[key]` 记录这一项是怎么放的（给日志与对拍用）。
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    n_dev = mesh.devices.size
    sizes = role_sizes(data, roles=roles)
    placed, plan = {}, {}
    for key, value in data.items():
        arr = onp.asarray(value)
        role = max((r for r in roles if key.startswith(r)), key=len, default=None)
        spec = P()
        how = "replicated"
        if role is not None and n_dev > 1:
            n = sizes[role]
            axes = [i for i, d in enumerate(arr.shape) if d == n]
            axis = ((arr.ndim - 2)
                    if (len(axes) > 1 and arr.ndim in (3, 4) and arr.shape[-2] == n)
                    else axes[-1])                # 事例轴在后（前面是 dplex/道轴）
            if n % n_dev == 0:
                parts = [None] * arr.ndim
                parts[axis] = "event"
                spec = P(*parts)
                how = "sharded axis %d" % axis
            else:
                how = "replicated (%d %% %d != 0)" % (n, n_dev)
        placed[key] = jax.device_put(arr, NamedSharding(mesh, spec))
        plan[key] = how
    return placed, plan


# ------------------------------------------------------------------ 分布式
def init_distributed():
    import jax
    coordinator = os.environ.get("JAX_COORDINATOR_ADDRESS", "")
    num_processes = int(os.environ.get("JAX_NUM_PROCESSES", 1))
    process_id = int(os.environ.get("JAX_PROCESS_ID", 0))
    if num_processes > 1:
        jax.distributed.initialize(coordinator_address=coordinator,
                                   num_processes=num_processes,
                                   process_id=process_id)
    return num_processes, process_id


def _broadcast(op, x, vector):
    from jax.experimental import multihost_utils
    packet = {"op": onp.asarray(op, dtype=onp.int32),
              "x": onp.asarray(x, dtype=onp.float64),
              "vector": onp.asarray(vector, dtype=onp.float64)}
    return multihost_utils.broadcast_one_to_all(packet)


def make_objective(impl):
    """jit 过的 (L, grad, hvp)，都吃 `(args, data)`。"""
    import jax
    lik = impl.likelihood
    g = jax.grad(lik, argnums=0)

    def hvp(args, vector, data):
        return jax.jvp(lambda a: g(a, data), (args,), (vector,))[1]

    return jax.jit(lik), jax.jit(g), jax.jit(hvp)


def _perturbed(x0, seed=20261027, rel=3e-3):
    rng = onp.random.default_rng(seed)
    scale = onp.where(onp.abs(x0) > 0, onp.abs(x0), 1.0)
    step = rel * scale * rng.choice([-1.0, 1.0], size=x0.size)
    step = onp.where(onp.abs(step) < 1e-2, 1e-2 * onp.sign(step + 1e-300), step)
    return x0 + step


def shard_check(impl, data, x0, mesh, tol=1e-12):
    """分片 vs 单卡：同一组点上的 `L` 与整条 `grad`。返回结果 dict（`ok` 字段）。"""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P

    roles = impl_roles(impl)
    jit_l, jit_g, _ = make_objective(impl)
    placed, plan = place_data(data, mesh, roles=roles)
    single = jax.device_put(data, jax.devices()[0])
    rep = NamedSharding(mesh, P())
    rows = []
    for tag, x in (("x0", x0), ("x1", _perturbed(x0))):
        l1 = float(jit_l(jax.device_put(x, jax.devices()[0]), single))
        g1 = onp.asarray(jit_g(jax.device_put(x, jax.devices()[0]), single))
        l2 = float(jit_l(jax.device_put(x, rep), placed))
        g2 = onp.asarray(jit_g(jax.device_put(x, rep), placed))
        dl = abs(l2 - l1) / max(abs(l1), 1e-300)
        dg = float(onp.linalg.norm(g2 - g1) / max(onp.linalg.norm(g1), 1e-300))
        rows.append({"point": tag, "L": l1, "L_rel": dl, "grad_rel": dg})
    n_sharded = sum(v.startswith("sharded") for v in plan.values())
    # 数值对上还不够：要确认事例轴的归约真的跨设备做了（闭包常量那种写法
    # 数值也对，但整份数据在一张卡上算）
    hlo = jit_g.lower(jax.device_put(x0, rep), placed).compile().as_text()
    all_reduce = "all-reduce" in hlo
    ok = (all(r["L_rel"] <= tol and r["grad_rel"] <= tol for r in rows)
          and n_sharded > 0 and all_reduce)
    return {"ok": bool(ok), "devices": mesh.devices.size, "n_sharded": n_sharded,
            "n_arrays": len(plan), "all_reduce": all_reduce, "plan": plan,
            "points": rows, "tol": tol}


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_dir")
    ap.add_argument("--impl", default="", help="缺省 <case_dir>/likelihood.py")
    ap.add_argument("--basis", default="auto",
                    choices=("auto", "cartesian", "helicity_cascade"))
    ap.add_argument("--n-data", type=int, default=0, help="0 = 全部")
    ap.add_argument("--n-mc", type=int, default=0, help="0 = 全部")
    ap.add_argument("--x0", default="", help="起点 .npy（缺省 impl.initial_args）")
    ap.add_argument("--method", default="Newton-CG")
    ap.add_argument("--maxiter", type=int, default=0)
    ap.add_argument("--xtol", type=float, default=1e-8)
    ap.add_argument("--out", default="", help="结果目录（缺省 <case_dir>/fit/<basis>）")
    ap.add_argument("--check-only", action="store_true",
                    help="只做分片对拍与一次求值，不拟合")
    ap.add_argument("--no-check-shard", action="store_true",
                    help="多卡时跳过拟合前的分片对拍（单卡放不下全量数据时用）")
    ap.add_argument("--json", action="store_true", help="--check-only 的结果打成 JSON")
    ap.add_argument("--deps-lock", default=os.environ.get("PWACG_DEPS_LOCK", ""),
                    help="依赖锁文件（缺省读 $PWACG_DEPS_LOCK）；版本不符则在拟合前报错退出")
    args = ap.parse_args(argv)

    from agent.likelihood import preflight
    preflight.check(lock=args.deps_lock or None)

    num_processes, process_id = init_distributed()
    is_chief = process_id == 0

    import jax
    from jax.experimental import multihost_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from scipy.optimize import minimize
    jax.config.update("jax_enable_x64", True)

    def log(msg):
        if is_chief and not args.json:
            print(msg, flush=True)

    case_dir = os.path.abspath(args.case_dir)
    if args.basis == "auto":
        import glob as _glob
        if (os.path.exists(os.path.join(case_dir, "params", "fit_start.cartesian.toml"))
                or _glob.glob(os.path.join(case_dir, "tensors", "*", "cartesian", "*.npy"))):
            args.basis = "cartesian"
        elif (os.path.exists(os.path.join(case_dir, "params", "fit_start.helicity_cascade.toml"))
              or _glob.glob(os.path.join(case_dir, "tensors", "*", "helicity_cascade", "*.npy"))):
            args.basis = "helicity_cascade"
        else:
            args.basis = "cartesian"
    impl = load_impl(args.impl or os.path.join(case_dir, "likelihood.py"))
    # 在 CPU 上读：生成代码里若有 jnp 调用，也不会先把全量数据落到 GPU0
    try:
        cpu = jax.default_device(jax.devices("cpu")[0])
    except RuntimeError:                      # JAX_PLATFORMS 没开 cpu 后端
        cpu = _null()
    with cpu:
        data = impl.load_data(case_dir, args.basis, args.n_data, args.n_mc)
        x0 = onp.asarray(onp.load(args.x0) if args.x0
                         else impl.initial_args(case_dir, args.basis), dtype=onp.float64)
    bad = [k for k, v in data.items() if not isinstance(v, onp.ndarray)]
    if bad:
        raise SystemExit("load_data 必须返回 numpy 数组（驱动负责放设备）：%s" % bad)
    roles = impl_roles(impl)
    mesh = Mesh(jax.devices(), axis_names=("event",))
    log("processes=%d devices=%d %s  sizes=%s  n_free=%d"
        % (num_processes, len(jax.devices()), [str(d) for d in jax.devices()][:4],
           role_sizes(data, roles=roles), x0.size))

    check = None
    if num_processes == 1 and len(jax.devices()) > 1 and not args.no_check_shard:
        check = shard_check(impl, data, x0, mesh)
        for r in check["points"]:
            log("shard check %s: L=%.12g  L_rel=%.2e  grad_rel=%.2e"
                % (r["point"], r["L"], r["L_rel"], r["grad_rel"]))
        log("shard check: %s（%d/%d 个数组分片，all-reduce=%s）"
            % ("OK" if check["ok"] else "FAIL", check["n_sharded"], check["n_arrays"],
               check["all_reduce"]))
        if not check["ok"] and not args.check_only:
            raise SystemExit("分片结果与单卡不一致，拒绝拟合")

    with jax.set_mesh(mesh) if hasattr(jax, "set_mesh") else _null():
        placed, plan = place_data(data, mesh, roles=roles)
        for k, v in plan.items():
            log("  %-28s %-16s %s" % (k, str(onp.shape(data[k])), v))
        jit_l, jit_g, jit_h = make_objective(impl)
        rep = NamedSharding(mesh, P())

        def put(v):
            return jax.device_put(onp.asarray(v, dtype=onp.float64), rep)

        t0 = time.time()
        value0 = float(jit_l(put(x0), placed))
        jax.block_until_ready(jit_h(put(x0), put(onp.ones_like(x0)), placed))
        log("compile + first eval: L(x0)=%.12g  %.1fs" % (value0, time.time() - t0))

        if args.check_only:
            if is_chief:
                res = {"L_x0": value0, "devices": len(jax.devices()),
                       "processes": num_processes, "shard_check": check}
                print(json.dumps(res, indent=1) if args.json else "check-only: done")
            ok = check is None or check["ok"]
            return 0 if ok else 1

        if num_processes > 1:
            multihost_utils.sync_global_devices("fit-smoke-complete")

        zero = onp.zeros_like(x0)

        def raw_l(x):
            return float(jit_l(put(x), placed))

        def raw_g(x):
            return onp.asarray(jit_g(put(x), placed))

        def raw_h(x, v):
            return onp.asarray(jit_h(put(x), put(v), placed))

        if num_processes > 1 and not is_chief:
            while True:
                pk = _broadcast(OP_STOP, zero, zero)
                op = int(onp.asarray(pk["op"]))
                if op == OP_STOP:
                    return 0
                x, v = onp.asarray(pk["x"]), onp.asarray(pk["vector"])
                if op == OP_OBJECTIVE:
                    raw_l(x)
                elif op == OP_GRADIENT:
                    raw_g(x)
                elif op == OP_HESSIAN_PRODUCT:
                    raw_h(x, v)
                else:
                    raise ValueError("unknown optimizer request op: %s" % op)

        def dispatch(op, x, v=None):
            if num_processes > 1:
                _broadcast(op, x, zero if v is None else v)

        def objective(x):
            dispatch(OP_OBJECTIVE, x)
            return raw_l(x)

        def gradient(x):
            dispatch(OP_GRADIENT, x)
            return raw_g(x)

        def hessp(x, v):
            dispatch(OP_HESSIAN_PRODUCT, x, v)
            return raw_h(x, v)

        it = [0]
        start = time.time()

        def callback(x):
            it[0] += 1
            log("iter %d: L=%.12g  %.1fs" % (it[0], objective(x), time.time() - start))

        opts = {"disp": False}
        if args.method.lower() == "newton-cg":
            opts["xtol"] = args.xtol
        if args.maxiter > 0:
            opts["maxiter"] = args.maxiter
        kw = {"hessp": hessp} if args.method.lower() in _HESSP_METHODS else {}
        try:
            result = minimize(fun=objective, x0=x0, jac=gradient, method=args.method,
                              callback=callback, options=opts, **kw)
            xf = onp.asarray(result.x)
            eye = onp.eye(xf.size)
            hess = onp.column_stack([hessp(xf, eye[:, i]) for i in range(xf.size)])
            hess = 0.5 * (hess + hess.T)
        finally:
            if num_processes > 1:
                _broadcast(OP_STOP, zero, zero)

    if not is_chief:
        return 0
    # 整体模长与整体相位是两个精确零方向（规范冗余），Hessian 奇异是常态：用 pinv
    cov = onp.linalg.pinv(hess)
    errors = onp.sqrt(onp.clip(onp.diag(cov), 0.0, None))
    out = args.out or os.path.join(case_dir, "fit", args.basis)
    os.makedirs(out, exist_ok=True)
    onp.save(os.path.join(out, "x.npy"), xf)
    onp.save(os.path.join(out, "errors.npy"), errors)
    onp.save(os.path.join(out, "hessian.npy"), hess)
    summary = {
        "case": os.path.basename(case_dir), "basis": args.basis,
        "method": args.method, "success": bool(result.success),
        "status": int(result.status), "message": str(result.message),
        "nit": int(getattr(result, "nit", -1)), "L_start": value0,
        "L_final": float(result.fun), "seconds": time.time() - start,
        "devices": len(jax.devices()), "processes": num_processes,
        "n_free": int(xf.size), "paths": free_paths(case_dir, args.basis),
        "x": [float(v) for v in xf], "errors": [float(v) for v in errors],
    }
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    log("fit done: success=%s L=%.12g nit=%s -> %s"
        % (result.success, result.fun, summary["nit"], out))
    return 0


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    sys.exit(main())
