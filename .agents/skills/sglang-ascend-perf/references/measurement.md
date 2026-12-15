# 跑分口径与共同窗口

## 服务化 AISBench

同一次运行的 `gsm8k.json` 和 `gsm8k.csv` 放在一起，文件名可换，前缀要一致。

```bash
python3 scripts/perf_report.py aisbench /path/to/gsm8k.json --cards 8
```

脚本按 JSON 的 `total` 和 CSV 的 `Stage=total` 解析，保留原始单位。返回码 1 表示存在失败请求，2 表示输入或格式不匹配。其他版本字段不同时先查原始表头。不要为了得到数字而静默选择其他吞吐列。

- 单卡输出 = JSON 的 `Output Token Throughput` / 约定卡数。混部通常取服务占用的总卡数。PD 分离注明分母是 D 卡还是 P+D，必要时两者都报。保留总吞吐及实际卡数。
- 交叉核对 `Total Generated Tokens / Benchmark Duration 秒`、成功数、请求输出长度。检查错误、提前结束、超长截断、重试和异步排队。缓存命中报告中核对实际命中 token 数。100% 共享输入不保证冷启动就有 100% 命中。
- 按要求读 Average 或 P99。TTFT 包括到首 token 的等待。单请求 TPOT 常用首 token 后耗时除以其余 token 数。ITL 取决于客户端收到的事件粒度，流式合包会改变观测值。以对应版本统计实现为准，不用吞吐倒数替代 Average TPOT。
- 检查请求数与并发的比例、是否有稳态和尾部。报告并发上限及实际并发。只调并发时固定数据集、前缀填充过程、请求总数与其他参数。先粗扫找到吞吐拐点，再在满足延迟约束的一侧细扫。

**算例**　4096 条全部成功，生成 4194304 tokens，时长 205699.9951 ms，原始输出 20390.3943 tok/s。8 卡折合 2548.7993 tok/s/卡。若要求 2708 且 Average TPOT < 20 ms，实测 20.4 ms，两项都没过。相对当前吞吐还需要提升约 6.25%。即使中位 TPOT 19.4 ms，也不能用来通过 Average 门槛。

## 离线 steady-decode

以下只针对带 `steady-decode` 子命令、按 `forward_iter` 记录完成时间的实现。先检查实际导入的 `sglang/benchmark/steady_decode.py` 中 `summarize`、`workload` 和 CLI 帮助。若只有 result.json，可直接按下列公式核算，缺少 rank 文件就无法独立验证窗口。

```bash
python3 -m sglang.benchmark.offline_throughput steady-decode --help
python3 scripts/perf_report.py decode /path/to/bs8 --warmup 50 --host
python3 scripts/perf_report.py decode /path/to/single-run.zip --dp 32 --warmup 50 --steps 60
```

输入目录直接包含 `rank-0.json` 等文件，也可传只含一个批次的 zip。每个 rank 文件是 `[iteration, 本地完成时间秒, 最短上下文, 最长上下文]` 列表，由原观察器提前筛选满批且无结束请求的有效点。结果缺失时显式传 DP 和 steps。脚本不猜缺失的尾部 rank，不从部分卡推算成绩。返回码 1 表示无有效窗口或复算字段不符，2 表示输入缺失或格式错误。

### 时间窗口

- 对所有 rank 的迭代号求交集，找第一段足够长的连续序列。需要 W+M+1 个共同时间点。预热 50 步、测量 60 步对应 111 个点。首个有效点 177 时，测量 227 到 287，共 60 个间隔。不能拼接离散点或挑最快一段。
- 每个 rank 在自己单调时钟上做终点减起点。`window_seconds_per_rank` 是整个窗口的秒数。一轮投机可产出多个 token。这个实现使用 rank 0 的秒数，其他版本可能取最大值或设备事件，先核实。
- 若仅 rank 0 开 profiling 且窗口时间偏长，保留原结果并关采集复跑。其他 rank 也可能等待它。中位数可诊断偏差，不能换掉原分母上报。
- `--host` 额外读取 `host-timing-dpN.csv`，对 (first_iter, last_iter] 内同 rank、同迭代的 enter/exit 配对。输出为所有匹配调用的分布，缺文件和不配对数另列。事件相互嵌套。

### 吞吐换算

对 CP=1、每卡一个 attention DP 的该离线脚本，设每 DP 批量 B，投机长度 N，假定接受率 A，窗口步数 M，rank 0 时长 T 秒。

| 字段 | 公式 |
|---|---|
| decode_avg_sps，步/秒 | M / T |
| decode_tokens_per_s_per_device，全接受折算 | SPS × B × (1 + N) |
| plot_tokens_per_s_per_user，假定接受率下单用户速度 | SPS × (1 + N × A) |
| plot_tokens_per_s_per_device，假定接受率下单卡吞吐 | 单用户速度 × B |
| 折算 TPOT，ms | 1000 / 单用户速度 |

例如 60 步用 1.28156045 秒，B=8、N=3、A=0.75。SPS 约 46.818，假定每步 3.25 token，折算 152.16 tok/s/用户、1217.27 tok/s/卡，折算 TPOT 约 6.57 ms。全接受列为 1498.17。两列都没有累计真实接受 token。

实际接受长度会改变 KV 增长、扩页、路由和提前退出的时点，因而可能影响 T。把 N 从 3 换成 5 会把折算系数从 3.25 提到 4.75，单列实验。跨框架先对齐 N、接受率定义、上下文、共享比例、每卡请求数和计时范围。此实现 `input_len=131072, suffix_len=4096` 对应 126976 个共享前缀 token，检查实际起始上下文是否合理。

### No common steady window

1. 缺 rank 文件时，核对同一个全新 RUN_ID、共享目录可见性、节点编号和首个异常。每台独立使用时间戳或 PID 会把结果分散到多个目录。其他节点的 Gloo 断连经常出现在首个进程退出之后。
2. `eligible=0` 时看各 rank 的 `decode_bs_counts`、队列、实际每 DP 的 max_running_requests、free slots、延迟准入、SWA 和主池预算。若目标 16 长期停在 15，先查第 16 条在哪个条件被拒绝。增加测量时长不能解决从未满批。
3. 各卡都够但连续交集短，比较首尾迭代、P 完成时刻、请求结束和中间断点。若该版本有 `--bench-sync-decode-start`，用它验证 P 进度错位。若只是输出预算不足，试 `--bench-extra-decode-steps 64` 延长预算并记录上下文。两项均是实验变量。
4. 仍无窗口要报告失败。降低测量步数只作单独标注的探索数据。保持正式口径，先解决卡间错位。
