# 环境核验和实验选择

## 换机器或换镜像时

在有权限的 Linux 宿主机上执行。省略 `--container` 时只读取当前环境。容器模式通过 docker exec 启动短时 Python 进程，不需要安装包。缺少权限或命令时报告可能不完整。

```bash
python3 scripts/a5_probe.py --label base --container "$CONTAINER" --samples 3 --interval 2
python3 scripts/a5_probe.py --label candidate --container "$CONTAINER" --samples 3 --interval 2
python3 scripts/a5_probe.py --compare base.json candidate.json
```

前两行分别在对应机器上执行，取回 JSON 后再比较。同名输出会加时间戳，使用实际文件名。空闲采规格，带载采频率、功耗、温度和利用率。建议让相同工作量覆盖采样区间，采集开销单独评估。

- 先看完整 SKU。历史机器同为 Ascend950DT，9572 与 9582 的驱动 AI Core 数分别为 28 和 32。CANN 匹配的配置显示 Vector 分别为 56 和 64。不能按核心数等比折算服务性能。区分驱动读数和平台文件中的标称值。
- 再看 CPU governor、SMT、NUMA 距离、内存插槽、NPU CPU affinity、容器 CPU 配额及内存上限。主机卸载和长上下文场景尤其要查远端 NUMA 访问。空闲低频不能证明带载降频。
- HBM 频率及带宽利用率不能推出峰值 GB/s。UB 端口值可能是枚举编码。确认实际数据路径，分别测设备访存和相同拓扑、消息大小及并发度下的集合通信，避免把管理网卡速率当成 NPU 互联速率。
- 宿主机与容器 CANN、driver、firmware 版本文件可能不同。`probe_env` 只代表采集进程。服务脚本 source 顺序、PYTHONPATH、可编辑安装、JIT 缓存及实际加载的扩展都要在相同执行环境核对。跨环境传递前检查报告中是否包含不宜公开的型号、配置或提交标识。

在服务同一个 shell 中加载相同环境后，可用以下命令定位 Python 入口。直接查 git 工作树或 pip 版本还不足以确认 worker 路径。不要打印完整环境变量或认证信息。

```bash
python3 - <<'PY'
import importlib.util
import sys
print(sys.executable)
for name in ("sglang", "sgl_kernel_npu", "torch_npu", "deep_gemm"):
    spec = importlib.util.find_spec(name)
    print(name, spec.origin if spec else "not found")
PY
```

在导入路径对应的仓库记录 `git rev-parse HEAD`、`git status --short`、关键文件内容和 worker 最终解析值。只用 `git reset <commit>` 可能保留工作区旧文件。先比对，别覆盖未提交修改。若要验证自定义算子，沿着调用点、后端分支、扩展路径到 profiling 的 kernel 名和输入形状逐项确认。

## 按症状选一个实验

| 场景 | 优先核对 | 下一步 |
|---|---|---|
| 混部，标称纯 D，但 TPOT 尖峰 | 前缀命中长度、冷请求比例、批次内是否穿插 Prefill、调度日志 | 单独预热重复前缀，比较有无新 P 插入的完整 decode 步。若确认被打断，才对照分块或 prefill 间隔，同时报告 TTFT、排队和饥饿 |
| DSV4.1 interleave CP | 在当前代码查 `validate_deepseek_v4_cp`、最终 attention DP 和 CP、图与 DSpark PD 的联合校验 | 对采用 `attn_cp_size=tp_size//attn_dp_size` 的 NPU 实现，TP8、attention DP4 对应 CP2。检查 `--enable-prefill-cp --cp-strategy interleave`，避免把独立副本 DP 当作 attention DP。P 开 CP 时核对 D 是否要求 CP1，检查 Prefill 图兼容性 |
| CP 后输出异常 | 各 rank 的全局 token 位置、interleave 顺序、padding、查表分片组 | Engram 若按整个 TP 分表，TP 归约时每一行必须查同一 ID。DP4×CP2 中只收集 CP 组可能漏掉其他 DP。用不同请求混批检验 gather 和 scatter 的逆映射 |
| 长输出卡在准入 | full KV、SWA 各池可用量、申请估算、每 DP 上限、队列及重试时间线 | 固定短输入、单并发，扫描输出上限。区分预估预算和实际滑窗驻留量。`SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` 在有消费点的版本可做诊断，同时观察持续运行后的回收、重排和崩溃 |
| PD 传输报错 | P/D 同一 bootstrap room 的首个错误、worker 健康、页大小、dtype、KV 布局和传输后端 | 区分 HTTP 控制面、内存注册及真实传输。健康接口成功不能证明数据面已通。先查首个设备或传输异常，再看 AbortReq 和释放 KV 时的异步报错 |
| HiCache 命中率好但吞吐低 | 分开设备、主机、外部存储三层，核对命中字节量、预取等待、回写和搬运 | 固定前缀分别比较冷、设备热、仅主机热、仅外部热。只在隔离实例控制缓存状态。Mooncake Store 和 PD 传输可独立配置，切换传输引擎后确认实际 provider |
| MoE 或 CANN 升级回退 | P、D、target、draft 四条实际 dispatch 路径，量化方法、专家数、冗余与路由分布 | 同一栈内先只变一个 backend。跨栈对照需保持拓扑和批量。若切换 P 与 D 后差距消失，分别回切定位。记录各 rank token 最大值与均值、通信等待以及 buffer 容量 |
| 加了融合却没命中 | 看真实 forward mode 和图捕获路径 | DSpark 的 target verify、draft block、普通 decode 可能走不同分支。对照 shape 和调用次数，检查是否触发 fallback、重新编译或引入额外格式转换 |

## 精度与一致性

- 调优对照保持权重、tokenizer、模板、采样、随机种子和停止条件。固定 token ID 输入先做 greedy，记录逐 token 首次分叉及其前面的 top logprob 间距，再做代表性任务评估。单条答案正确不能代替精度回归。
- 同输入重复得到不同文本时，先固定同一 DP 多次，再轮询 DP，改变批量、缓存状态、图、投机，逐个控制变量。检查同一 rank 内是否已经分叉。关注页边界、尾块与首次改变物理布局的位置。
- 一个实测案例中，SWA 128 在上下文 129 跨页。MQSMLA 按物理地址重新排序成对搬运，改变了浮点归约顺序。复现时保持逻辑 KV 不变，交换物理页及其映射，比较输出张量。仅改变块表而不搬数据会改变输入语义。
- 该实现的 `_batch_consistency_enabled` 读取 torch_npu 确定性等级 3。若当前包也有该路径，可在独立副本对照顺序搬运，或在每个 worker 捕图前试验全局等级。后者会影响其他算子。不要假设存在算子专用环境变量，也不要承诺所有模型与并发均逐位一致。
