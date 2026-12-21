# Orchestra Multi-System Receipts (2026-12-21)

This note records sanitized, hash-verified multi-system receipts collected across Arrow Lake-S, OptiPlex 7010 Plus, and Dual-Socket Xeon Skylake-SP platforms. Machine-readable summary: [`benchmarks/receipts/orchestra_20261221_summary.json`](../benchmarks/receipts/orchestra_20261221_summary.json).

All power figures labeled `Intel RAPL` are **on-package Intel RAPL `pkg` and `psys` measurements, NOT external wall-meter measurements**. All internal addresses, hostnames, and local filesystem paths are scrubbed; existing PR #1 and v1.1 receipts remain untouched.

---

## 1. Live Arrow Lake 3-Engine Unthrottling (`H4B` / `T5` — `EXPLORATION`, `N=2`)

> **Provenance & protocol deviation:** Strictly **`EXPLORATION` (`N=2`, `16.0 s` windows)**. The frozen `T5` tournament protocol specifies the primary Arrow Lake pair with NTP-aligned `32.0 s` windows; this live run substituted an alternate Arrow Lake second host (NPU clocks `1366–1400 MHz` vs `1633 MHz` on the primary host) and `16.0 s` windows. Consequently, it is **excluded from primary `T5` tournament scoring** and recorded as exploratory silicon evidence only.

- **Hardware:** Arrow Lake Core Ultra 5 235T Node A + Arrow Lake Core Ultra 5 235T Node B (isolated Ollama `0.40.18` + OpenVINO NPU `static FP32 [1, 256]`, zero `FakeQuantize`, `openvino#40411` guard active).
- **Comparison:** `2×(t=0)` (two nodes running NPU + Arc Vulkan LLM with `0` CPU embedding threads) vs `1×(t=14)` (one node running all three engines concurrently at `14` CPU embedding threads), counterbalanced AB/BA repeats (`N=2`).
- **Raw receipt SHA-256 prefix:** `ea11a428f8ee`.

| Metric (Intel RAPL on-package — NOT wall meter) | `2×(t=0)` Mean | `1×(t=14)` Mean | Ratio / Delta | Gate |
| --- | ---: | ---: | ---: | :---: |
| Arc Vulkan LLM decode (`tok/s`) | **`40.50`** | `8.75` | **`4.63×`** (`4.6286×`) | PASS (`>2.5×`) |
| Arc active clock (`MHz`) | **`876.47`** | `342.64` | **`2.56×`** (`2.5580×`) | Unthrottled |
| Intel RAPL `psys` (`W`) | **`116.06`** | `128.76` | **`-9.86%`** (`-9.8615%`) | PASS (`±10%` agg) |
| Intel RAPL `pkg` (`W`) | **`51.71`** | `74.34` | **`-30.44%`** (`-30.4439%`) | Lower pkg |
| Combined utility / `psys` W | **`5.971`** | `2.820` | **`2.12×`** (`2.1170×`) | Higher efficiency |
| Embeddings (`sent/s`) | `288.00` | `275.66` | **`1.045×`** (`1.0448×`) | **MISS** (`<1.2×` / `<1.15×`) |

- **Honest verdict:** `hypothesis_confirmed=false` due to the embedding ratio miss (`1.0448×`, partly affected by Node B's lower NPU clocks `1366–1400 MHz`). Note repeat-level `psys` deltas were `-9.31%` and `-10.41%` (only the aggregate falls inside `±10%`).
- **Single-node CPU-thread sweep (`RC6` & E-core pinning finding):**

| CPU Embed Threads | `psys` (W, RAPL) | `pkg` (W, RAPL) | Embed (`sent/s`) | LLM (`tok/s`) | Arc (`MHz`) | `RC6` Idle | PL1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0` | `58.86` | `26.91` | `155.13` | `19.72` | `904.41` | **`38.60%`** | No |
| **`2` (E-core pinned)** | `80.61` | `42.88` | **`181.38`** (`+16.9%`) | **`19.59`** | **`1305.88`** | **`38.64%`** | **No** |
| `7` | `126.22` | `74.90` | `253.00` | `9.69` | `402.94` | `14.45%` | Yes |
| `14` | `115.78` | `66.08` | `251.09` | `8.22` | `338.24` | `16.20%` | Yes |

`t=2` E-core pinning recovered `+26.25 sent/s` (`+16.9%`) embedding throughput over `t=0` with essentially zero LLM penalty (`19.59` vs `19.72 tok/s`) and zero PL1 capping, keeping `RC6` idle at `38.64%` (vs `14.45–16.20%` at `t=7/14`).

---

## 2. Automatic Node Onboarding — 4-Node `F59` Replication (`H4C` Gen 1–4, `BOARD`)

- **Protocol:** **Prior-receipt-blocked (2 unseen hosts, 2 development hosts)**, freeze-before-validate prediction on four bare-metal **OptiPlex 7010 Plus** systems using real `ext4` `O_DIRECT` NVMe sequential reads (`64 → 128 MiB`, zero tmpfs/page-cache warnings). Because Gen 2 iterated on Node 4's Gen 1 results and Gen 3 iterated on Node 1's Gen 2 results, **Nodes 1 and 4 are development hosts**; only **Nodes 2 and 3 are truly unseen new hosts**. Acceptance target: `<60 s` calibration and `<10%` MAPE across 4 workloads (`STREAM`, dense FP32 `GEMM`, `O_DIRECT` storage, quantized LLM decode proxy).
- **Combined 4-node Gen 4 audit:** `VERDICT: BOARD`, `0 P0 / 0 blocking P1`.

| Generation, Host & Role | UTC | Receipt SHA Prefix | Calib (`s`) | `STREAM` Err | `GEMM` Err | Storage Err | Decode Err | MAPE | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| *Gen 1 — Node 4 (dev host)* | `06:26Z` | `f199e155e660` | `0.325` | `+140.11%` | `+437.89%` | `-92.90%`\* | `+164.49%` | **`208.85%`** | `PARTIAL` |
| *Gen 2 — Node 1 (dev host)* | `08:37Z` | `105757d11621` | `0.323` | `-18.13%` | `-9.81%` | `-10.06%`† | `-9.68%` | **`11.92%`** | `FAIL` |
| *Gen 3 — Node 1 (dev host)* | `08:59Z` | `43f0a2d64939` | `0.259` | `+1.97%` | `-9.13%` | `+26.81%` | `+4.99%` | **`10.73%`** | `PARTIAL` |
| Gen 4 — Node 1 (dev host) | `09:12Z` | `48be1bbe652c` | `0.309` | `-11.54%` | `-8.97%` | `-5.07%` | `-2.67%` | **`7.06%`** | **PASS** |
| **Gen 4 — Node 2 (unseen host)** | `09:31Z` | `009e1e883ecf` | `0.382` | `-21.28%` | `-9.61%` | `+1.04%` | `-12.75%` | **`11.17%`** | `PARTIAL` |
| **Gen 4 — Node 3 (unseen host)** | `09:32Z` | `d258c00f601d` | `0.329` | `-10.41%` | `-9.04%` | `-2.50%` | `-13.06%` | **`8.75%`** | **PASS** |
| **Gen 4 — Node 4 (dev host)** | `09:33Z` | `8443d206e4bf` | **`0.430`** | **`+3.08%`** | **`-3.05%`** | **`-2.16%`** | **`+2.79%`** | **`2.77%`** | **PASS** |

\* *Gen 1 disclosure:* Storage read hit page cache (`10,979.3 MB/s`) despite eviction request; even excluding storage, Gen 1 MAPE was `247.5%`.
† *Gen 2 disclosure:* Storage read also hit page cache (`12,469.1 MB/s`) before `O_DIRECT` was introduced in Gen 3.

- **Aggregate Gen 4 metrics (4 nodes; unseen vs dev split disclosed):**
  - **Truly unseen new-host replication (Nodes 2 & 3 only):** **`1/2` (`50%`) `<10%` PASS** (`Node 2: 11.17% PARTIAL`, `Node 3: 8.75% PASS`).
  - **All 4 nodes combined (incl. 2 dev hosts):** **`3/4` (`75%`) `<10%` PASS**; mean MAPE **`7.44%`** (`7.4382%`); median MAPE **`7.91%`** (`7.9079%`).
  - Storage APE range (Gen 4): **`1.04%–5.07%`** (`1.0352%–5.0699%`).
  - Same-host dev-iteration improvement (Node 4, Gen 1 → Gen 4): **`208.85% → 2.77%`** = **`75.44×` error reduction** (`75.434×` unrounded) in `0.430 s`, with every single metric `<=3.08%` error.
- **Disclosures:** All bare-metal nodes reported `RAPL_UNREADABLE_NO_ROOT` (safe thermal/power guards verified). Decode validations used the documented dense-inference fallback. Individual `STREAM` errors exceeded `10%` on `3/4` nodes (aggregate MAPE determines `PASS`).

---

## 3. ISA Reversal Replication (`H4A` / `F41`, `BOARD` — Exploratory `n=2`)

- **Hardware & model:** Dual-Socket Xeon Skylake-SP (Platinum 8164, `-t 8`), `Qwen3-Coder-30B-A3B-Q4_K_M.gguf` (`18,556,689,568` bytes).
- **Raw receipt SHA-256 prefix:** `7eb715da1a3b`.

| Arm | `pp256` Prefill (`tok/s`, mean ± sd) | `tg128` Decode (`tok/s`, mean ± sd) |
| --- | ---: | ---: |
| `avx2_fma_256` | **`70.0828 ± 0.9749`** | **`16.3316 ± 0.0577`** |
| `avx512_prefer512` | `67.2058 ± 1.0414` | `15.2227 ± 0.1210` |
| **AVX2 advantage vs AVX-512** | **`+4.28%`** (`+4.2809%`) | **`+7.28%`** (`+7.2846%`) |

- **Replication:** Directionally replicates the prior Div3A measurement (`+8.33%` decode, `+6.76%` prefill).
- **Honest disclosures (non-blocking audit advisories):**
  - Sample size is `n=2` repetitions (exploratory; prefill `t ≈ 2.85, p ≈ 0.1`).
  - `avx512_prefer256` binary was absent (`rc=127`); `llama-cli` parity returned `UNVERIFIED_ZERO_TOKENS` (`--no-conversation` unsupported).
  - Both arms reported the same build commit without storing binary SHA-256 or CPU-feature flags, so ISA identity rests on the build directory label.
  - Virtualized guest exposed `0` `scaling_cur_freq` samples.
  - Attempt 1 tripped an external UPS load guard fail-closed (`96.0% >= 90.0%`) before saving JSON; Attempt 2 completed cleanly (`rc=0`).
