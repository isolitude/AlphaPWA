# 从四动量到张量缓存（`case.py build`）

## 1. 输入：四动量

每个 role 一份 npz，键 = `[input].keys`，每个值 `(N, 4)`，布局 `x, y, z, E`
（`[input].layout` 可改，默认就是 x,y,z,E）。四动量由 tf-pwa 造（生产口径），
或从外部样本切前缀。

两代布局（`agent/likelihood/build/p4.py`）：

```toml
# 旧：单文件，data 取前段、mc 取后段、truth = mc 前缀
[case]
n_events = 20000
# data/momenta.npz -> data = [0, n_data)，mc = [n-n_mc, n)

# 新：逐 role 声明
[[p4]]
role = "data"
file = "data/momenta_data.npz"   # 相对 case 目录
n = 10000
seed = 101

[[p4]]
role = "mc"
file = "data/momenta_mc.npz"
n = 1200000

[[p4]]
role = "truth"
file = "data/momenta_truth.npz"
existing = true                  # 我自己准备，不要生成
```

两个 role 可以指向同一个文件（事例数必须相同），此时共用一份缓存。

## 2. 一条命令构建

```bash
cd AlphaPWA
$PY -m agent.likelihood.build.case build cases/<case>
# 只重建一环（调试用）
$PY -m agent.likelihood.build.case build cases/<case> --only tensors
$PY -m agent.likelihood.build.case build cases/<case> --force
```

`--only` 取值：`specs | momenta | tensors | params | start | calibrate | readme`。
`--n-max` 限制事例数（调试）。

各环做什么、写什么：

| 环 | 做什么 | 产物 |
|---|---|---|
| `specs` | 从 `[[family]].spec` 找到 spec，拷进 `<case>/specs/`，附 provenance/sha1 | `specs/*.toml` |
| `momenta` | 逐 role 造/切四动量（tf-pwa `generate_phsp` 或 `--from-npz`），写 meta | `data/momenta*.npz` + `*.meta.json` |
| `tensors` | `agent.tensor emit` 出自足脚本 → 跑出各 basis 的 cache | `tensors/<spec>/<basis>/*.npy` |
| `params` | spec 的 `[[channel]]` → 耦合行；传播子 → 参数行 | `params/free_params.toml`、`params/resonances_config.toml` |
| `start` | 逐道归一化 + 坐标换算 | `params/fit_start.<basis>.toml` |
| `calibrate` | 反解两基的逐道复常数 | 只写 `tensors/index.toml` |
| `readme` | 从盘上产物写 case 自述 | `<case>/README.md` |

⚠️ cwd 必须是仓库根：产物脚本按相对路径读 `data/momenta.npz`，
`python -m agent.tensor` 也要求根在 `sys.path`。

## 3. 四动量用 tf-pwa 造

```bash
# 1) 把"造什么"抽成纯数据（读 case.toml + spec 的末态质量）
$PY -m agent.likelihood.build.case jobs cases/* --out /tmp/jobs.json

# 2) 在 tf-pwa 镜像里造（CPU 即可）
docker run --rm -v /tmp:/work -v $PWD/tmp/tf-pwa:/src:ro \
    -e PYTHONPATH=/src -e TF_CPP_MIN_LOG_LEVEL=3 tf-pwa-check:latest \
    bash -lc 'python /work/gen_phsp_tfpwa.py --jobs /work/jobs.json'

# 3) 把 npz 搬回 <case>/data/（容器挂载点外的写入会随容器消失）
```

* `gen_phsp_tfpwa.py` 零依赖（只要 tf-pwa + numpy），不 import 本仓库。
* 输出布局统一成 spec 的 `layout`；tf-pwa 原生 `(E,x,y,z)`，这里换序。
* **不要**用嵌套链 `(m0, [(m1,(d1,d2)), …])`：tf-pwa 对三层嵌套会
  `ValueError: too many values to unpack`；给扁平的末态质量列表，3/4/5/6 体都对。
* meta 里写三道自检：动量守恒、在壳、两体阈值。`verify_impl` 会读它，
  没有 meta（外部样本）就 SKIP 这几项。

## 4. 产物结构

```
cases/<case>/
├── case.toml                    人手写（生成器只读）
├── specs/<spec>.toml            冻结副本
├── data/momenta*.npz (+ meta)   四动量
├── tensors/<spec>/<basis>/*.npy 主 source 的 cache
├── tensors/<spec>/<basis>/<key>/ 其余 source 的 cache（key = 文件名去扩展名）
├── tensors/index.toml           形状/dtype/max/标定残差 + [[source]]/[[cache]]
├── params/free_params.toml      value/error/arg_index/fixed/prior_center
├── params/resonances_config.toml 逐族/逐道传播子、s、static、fixed
├── params/fit_start.<basis>.toml [[free]] value + 逐道 [scale]
├── gen/<spec>/                  emit 出的自足脚本
└── logs/build.log
```

`tensors/index.toml` 的 `[[cache]]` 段记录 `(spec, basis, roles) → 相对路径`，
是**生成期**找文件的依据；likelihood 运行时不读它。

## 5. `params` 的三份文件各管什么

* `free_params.toml`：一行一个**实参数**（复耦合拆成 `.const`/`.theta` 两行），
  带 `value/error/arg_index/fixed`，可选 `prior_center`。标签是**物理坐标**。
* `resonances_config.toml`：每个族一份，`default` 该族所有道乘哪些传播子，
  `channels` 逐道覆盖，`propagators.<id>` 给出 `type/node/s/fixed/static`；
  `s` 是**逐事例**取哪个子系统的平方不变质量。
* `fit_start.<basis>.toml`：拟合真正读的起点，**归一化坐标**：
  `[[free]].value` + 每族逐道的 `[scale]`（`g_i·scale_i` 里的那个 factor）。

> 归一化只做一次、只在这里。likelihood 里**不要**再算 `1/mean|T|`、不要改 x0。

## 6. 构建后自检

```bash
# 形状/道数/参数数是否与 spec 对得上
$PY - <<'PY'
import tomllib
idx = tomllib.load(open("cases/<case>/tensors/index.toml","rb"))
print([(c["spec"], c["basis"], c.get("roles")) for c in idx["cache"]])
PY

grep -c "^\[\[data\]\]" cases/<case>/params/free_params.toml
grep -c "^\[\[channel\]\]" cases/<case>/specs/<spec>.toml
```

* `free_params` 行数 = 2×耦合数 + 传播子参数数（`fixed` 的也在里面）。
* `fit_start` 里 `[scale]` 的每个道名都要在道表里出现。
* `index.toml` 的 `calibration_max_rel` 是**记录**，不是要乘的因子。
* 想快速确认 tensor 与 spec 一致：`$PY -m agent.tensor check <spec>`。

## 7. 常见失败

| 症状 | 原因 |
|---|---|
| `找不到 spec` | `[[family]].spec` 名字错，或新 spec 不在 `<case>/specs`、`PWA_SPEC_DIRS`、`agent/tensor/specs` |
| `ex2_…toml.toml` | 旧版拼接 bug；`case.toml` 里带不带 `.toml` 都行，现在不会了 |
| `LookupError: 找不到 def u_…` | 协变路线要求 `agent/tensor/chains/<chain>/<道>.py` 有手写函数；改用 `helicity_cascade` |
| `omega` 校验失败 | 树深 > 2 或各道树不同；omega 只能算“同树、深度 ≤ 2” |
| `momenta` 环报 `No module named tf_pwa` | 用 docker 那条路，或换有 tf-pwa 的环境 |
| 张量 dtype 是 float32 | 忘了 `JAX_ENABLE_X64` / `jax.config.update` |
| `params` 与道数对不上 | spec 改了道表但没重跑 `--only params --force`；旧 `fit_start` 也要一起重建 |
