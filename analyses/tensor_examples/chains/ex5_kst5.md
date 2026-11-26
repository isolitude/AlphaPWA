# 链 `ex5_kst5` —— psi2s → Kstar + Pim ; Kstar → phi + Pip ; phi → Kp + Km

> **本文件是生成物**，不要直接编辑。
> 事实部分由 [`gen_chain_docs.py`](gen_chain_docs.py) 从 [`analyses/tensor_examples/specs/ex5_kst5.toml`](../specs/ex5_kst5.toml) 自动导出；
> 叙述部分来自 [`notes/ex5_kst5.notes.md`](notes/ex5_kst5.notes.md)。
> 改完重跑：`python analyses/tensor_examples/chains/gen_chain_docs.py`

---

## 1. 拓扑（自动导出）

```text
psi2s  J=1  P=-1
├── Kstar      J=5  P=-1  → phi + Pip
│  ├── phi        J=1  P=-1  → Kp + Km
│  │  ├── Kp         J=0  P=-1   （末态）
│  │  ├── Km         J=0  P=-1   （末态）
│  ├── Pip        J=0  P=-1   （末态）
├── Pim        J=0  P=-1   （末态）
```

**深度 = 3**（最长路径上的边数）。

## 2. 粒子表（自动导出）

| 粒子 | $J$ | 宇称 | 质量 | 角色 | 允许的 $l$ |
|---|---|---|---|---|---|
| `psi2s` | 1 | -1 | 3.686 | 顶层 | 5 |
| `Kstar` | 5 | -1 | 2.3973 | 节点 | 5 |
| `phi` | 1 | -1 | 1.019 | 节点 | 1 |
| `Kp` | 0 | -1 | 0.493677 | 末态 | - |
| `Km` | 0 | -1 | 0.493677 | 末态 | - |
| `Pip` | 0 | -1 | 0.13957 | 末态 | - |
| `Pim` | 0 | -1 | 0.13957 | 末态 | - |

## 3. 道表与逐节点 $(l,s)$（自动导出）

道表来源：**显式 `[[channel]]`**（2 条）。

| 道 | 顶层 $(l,s)$ | `Kstar` | `phi` |
|---|---|---|---|
| `u_kst5_1` | (5,5) | (5,1) | (1,0) |
| `u_kst5_2` | (5,5) | (5,1) | (1,0) |

## 4. 计数律（自动导出）

| 节点 | 允许的 $(l,s)$ | $N$ |
|---|---|---|
| `psi2s` | (5,5) | 1 |
| `Kstar` | (5,1) | 1 |
| `phi` | (1,0) | 1 |
| **合计** | | **1** |

⚠️ 深度 = 3 > 2 ⇒ omega **不可用**（它只算 `D0*D1*D2`，会静默丢掉最内层的角分布）；即使非顶层节点都只有一个 $(l,s)$ 也一样。

## 5. 表象与 `emit` 可行性（自动导出）

| 表象 | kernel | 需要手写道 | 实测 `emit` | 说明 |
|---|---|---|---|---|
| `cartesian` | `covariant` | 是 | ✅ | 1 个脚本 |
| `helicity` | `helicity` | 是 | ✅ | 1 个脚本 |
| `helicity_cascade` | `helicity_cascade` | 否 | ✅ | 1 个脚本 |

（`emit` 一列是**实测**结果 —— 逐表象单独调 `emitter.emit`，不是靠文件存在推断。）

手写道（`agent/tensor/chains/kstpi/`，16 条）：`u_FF_1`, `u_FF_2`, `u_FP_1`, `u_FP_1_paper`, `u_FP_2`, `u_FP_2_paper`, `u_PF_1`, `u_PF_2`, `u_PP_1`, `u_PP_1_paper`, `u_PP_2`, `u_PP_2_paper`, `u_kst0_l`, `u_kst0_r`, `u_kst5_1`, `u_kst5_2`

深度 = 3 ⇒ omega **不可用**（`spec.py` 的分级检查会直接报错，不是静默出错）。

---

## 6. 叙述：做了什么、还有什么问题（手工）

### 这条链是什么

例 5 `ψ→K⁺π⁻K⁻π⁺` 的 **K\*₅(5⁻)** 部分。论文 431–623 行只给到 K\*₂，
这两条道的协变式是自行推导的，推导、唯一性论证与验证结果见
[`KST5_DERIVATION.md`](../../../agent/tensor/chains/kstpi/KST5_DERIVATION.md)。

$$
U^\mu=\epsilon^{\mu\nu\lambda\sigma}p_{\psi\sigma}\,
\tilde T^{(5)}_{(K^*_5\pi)\,\nu}{}^{ABCD}\,
\mathrm{Sym}_{\lambda ABCD}\Big[\epsilon_{\lambda\beta\gamma\delta}p^\beta_{K^*}
\tilde t^{(1)\delta}_{(12)}\,\tilde t^{(5)\gamma}_{(\phi\pi)\,ABCD}\Big]
$$

### ⚠️ A1 要用 `wn=True`

内层的 $\epsilon\cdot p_{K^*}$ 在 $K^*$ 静止系里带出一个 $m_{K^*}$，
即 Chung Eq.(64) 的 $W^n$（$K^*$ 节点 $n=1$）。与 `wn=False` 的级联比，
逐事例比值 ∝ $m_{K^*}$；`wn=True` 时两道共用一个实常数（≈ $-105/2^{15}$），rel ≤ 1.4e-14。

### 验收

运动学里 $m_{K^*}$ 取 1.3–3.3 GeV 六档下验证（否则 `wn` 的差别会被整体常数吸收），
A1 与对称/无迹/正交检查均 ≤ 1.4e-14。
