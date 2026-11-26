# 链文档索引

`analyses/tensor_examples/chains/` —— 每条**链**一份文档，记录拓扑、分波道表、表象可用性与数值注意点。

## 这些文档是怎么来的

**每份链文档都是生成物**，分两半：

| 部分 | 来源 | 例子 |
|---|---|---|
| **事实**（会自动同步） | 由 [`gen_chain_docs.py`](gen_chain_docs.py) 从 TOML **自动导出** | 拓扑、粒子表、道表、逐节点 $(l,s)$、计数律、表象可用性、`emit` 实测 |
| **叙述** | 手写在 [`notes/<chain>.notes.md`](notes/) | 物理背景、约定细节、注意事项、复现命令 |

所以**不要直接编辑 `chains/*.md`** —— 改 spec 或 `notes/*.notes.md`，然后：

```bash
# 重新生成全部链文档
python analyses/tensor_examples/chains/gen_chain_docs.py

# 只检查是否同步（不同步时非零退出）
python analyses/tensor_examples/chains/gen_chain_docs.py --check

# 打印某一份到 stdout（不写盘）
python analyses/tensor_examples/chains/gen_chain_docs.py --stdout b1pi
```

---

## 链索引总表

| 链 | 拓扑 | 深度 | 道数 | 表象 | 状态 |
|---|---|---|---|---|---|
| [`phif0`](phif0.md) | ψ→φf₀→(KK)(ππ) | 2 | 2 | cart / hel / **omega** | 生产链 |
| [`phif2`](phif2.md) | ψ→φf₂→(KK)(ππ) | 2 | 5 | cart / hel / **omega** | 生产链 |
| [`b1pi`](b1pi.md) | ψ→b₁π→(φπ)π→(KK)(ππ) | **3** | 8 | cart / hel / **cascade** | 深度 3 多分波 |
| [`rhopi`](rhopi.md) | ψ→ρ′π→(φπ)π→(KK)(ππ) | **3** | 2 | cart / hel / **cascade** | 修正版 + `wn=true` |
| [`rhof2_generic`](rhof2_generic.md) | ψ→ρf₂→(ππ)(ππ) | 2 | 5 | cart / hel / omega | 通用枚举验证链 |
| [`ex5_kst2`](ex5_kst2.md) | ψ→K*₂π→(φπ)π→(KK)(ππ) | **3** | 8 | cart / hel / **cascade** | 例 5（$J=2$） |
| [`ex5_kst0`](ex5_kst0.md) | ψ→K*₀π→(φπ)π→(KK)(ππ) | **3** | 2 | cart / hel / **cascade** | 例 5（$J=0$） |
| [`ex5_kst5`](ex5_kst5.md) | ψ→K*₅π→(φπ)π→(KK)(ππ) | **3** | 2 | cart / hel / **cascade** | 例 5（$J=5$，`wn=true`） |
| [`ex1_rho`](ex1_rho.md) | ψ→ρπ→(ππ)π | 2 | 3 | cart / hel / **cascade** | 例 1 三体置换 |
| [`ex1_rho3`](ex1_rho3.md) | ψ→ρ₃π→(ππ)π | 2 | 3 | cart / hel / **cascade** | 例 1（$J=3$） |
| [`ex1_rho5`](ex1_rho5.md) | ψ→ρ₅π→(ππ)π | 2 | 3 | cart / hel / **cascade** | 例 1（$J=5$） |
| [`ex2_rho`](ex2_rho.md) | ψ→ρ′π→(KK)π | 2 | 1 | cart / hel / **cascade** | 例 2 $K\bar K$ |
| [`ex2_kstar`](ex2_kstar.md) | ψ→K*K→(Kπ)K | 2 | 2 | cart / hel / **cascade** | 例 2 $K\pi$ |
| [`ex2_kstar3`](ex2_kstar3.md) | ψ→K*₃K→(Kπ)K | 2 | 2 | cart / hel / **cascade** | 例 2（$J=3$） |
| [`ex2_kstar5`](ex2_kstar5.md) | ψ→K*₅K→(Kπ)K | 2 | 2 | cart / hel / **cascade** | 例 2（$J=5$） |
| [`ex4_omega_kk`](ex4_omega_kk.md) | ψ→ωKK→(πππ)(KK) | **3** | 7 | cart / hel | 例 4 真三体节点 |
| [`ex6_phi4pi_ss`](ex6_phi4pi_ss.md) | ψ→φf_J→(KK)(σσ) | **3** | 14 | cart / hel / **cascade** | 例 6 σσ 子分支 |
| [`ex6_phi4pi_rr`](ex6_phi4pi_rr.md) | ψ→φf_J→(KK)(ρρ) | **3** | 14 | cart / hel / **cascade** | 例 6 ρρ 子分支 |
| [`ex6_phi4pi_f2s`](ex6_phi4pi_f2s.md) | ψ→φf_2→(KK)(f₂(1270)σ) | **3** | 20 | cart / hel / **cascade** | 例 6 f₂σ 子分支 |
| [`ex7_radiative_f0`](ex7_radiative_f0.md) | ψ→γf₀→γ(ππ) | 2 | 1 | **rad_cov / rad_hel** | 例 7 辐射（$f_0$） |
| [`ex7_radiative_f2`](ex7_radiative_f2.md) | ψ→γf₂→γ(ππ) | 2 | 3 | **rad_cov / rad_hel** | 例 7 辐射（$f_2$） |

---

## 三条核心表象边界

1. **深度 ≥ 3 ⇒ `omega` 不可用**：`omega` 只计算 `D0*D1*D2`，会漏掉最内层角分布；请改用 `helicity_cascade` 或 `cartesian`/`helicity`。
2. **非顶层多分波 ⇒ `omega` 容量不足**：如 `b1pi` 在 $b_1\to\phi\pi$ 节点允许 $(0,1)$ 与 $(2,1)$ 两波，`omega` 无法表达逐节点 $(l,s)$，必须用 `helicity_cascade`。
3. **置换族 / 镜像树 ⇒ `omega` 不可用**：`omega` 对整条链只构建一份公用 `Omega`，当道表存在 `tree` 覆盖时会静默算错；`spec.py` 已在校验阶段拦截，置换族请使用 `helicity_cascade` 或手写协变道。

## 相关文档

* [`../README.md`](../README.md) — `tensor_examples` 目录总览与运行示例
* [`../../../documentation/tensor_cache_generation.md`](../../../documentation/tensor_cache_generation.md) — 框架级张量缓存代码生成说明
* [`../../../agent/tensor/HELICITY_SPIN.md`](../../../agent/tensor/HELICITY_SPIN.md) — 半整数自旋 `jacob_wick` 开放外线自旋说明
