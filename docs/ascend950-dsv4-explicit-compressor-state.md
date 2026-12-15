# DeepSeek-V4 在 Ascend 950 上的压缩状态寻址设计

| 评审项 | 内容 |
| --- | --- |
| 需求编号 | AR-STATE-01 · 前缀复用正确性修复 |
| 适用范围 | SGLang，DeepSeek-V4，Ascend 950，常规执行、NPU 图回放及 P/D 分离 |
| 框架基线 | [SGLang #49000](https://github.com/sgl-project/sglang/pull/49000) 已合入，本文按 [5604b31](https://github.com/sgl-project/sglang/commit/5604b31bde2176322f9a43518d781ef2217b1e6f) 记录 |
| 必要依赖 | [sgl-kernel-npu #989](https://github.com/sgl-project/sgl-kernel-npu/pull/989) 提供匹配的 Ascend 950 压缩算子 |

**核心约束**　同一段前缀换到另一个请求槽后，压缩器仍须读到原前缀的有效历史。跨节点时，两端按逻辑 token 位置配对，各自解析物理行号。图回放时，算子持有的表地址固定，表中行号随本轮请求变化。

## 1. 失效场景与方案取舍

压缩器处理新的 token 时还需要此前的中间状态。C4 表示压缩比为 4 的路径，SWA 表示滑动窗口注意力。旧实现的 Ascend 950 将请求槽号传给算子，算子通过起始位置计算该槽对应环形存储区中的偏移。

1. 请求 A 在槽 2 完成前缀计算，缓存保留了可复用的 SWA 页面。
2. 请求 B 被调度到槽 7，命中同一前缀。它可以引用原有页面，槽号却变了。
3. 若继续按槽 7 读取 C4 历史，槽号和页面归属就可能不一致。地址即使合法，读到的历史仍可能出错。因此仅检查服务是否崩溃不足以验收。

| 方案 | 约束与代价 | 决策 |
| --- | --- | --- |
| 限制前缀只能在原请求槽复用 | 将缓存命中与调度槽生命周期绑定，限制槽复用 | 不采用 |
| 命中时把旧槽历史搬到新槽 | 需要追踪旧槽、复制完成时机及回收顺序，另需适配跨节点 | 不采用 |
| 根据当前页面生成显式物理行表 | 有建表与图回放刷新成本，可复用现有位置映射 | 采用，统一压缩器调用契约 |

本需求不改变调度策略、前缀命中规则、模型权重或压缩数学公式。C128 保留自身的位置映射。早期架构的 SWA 传输布局保持兼容。

## 2. 需求与模块边界

| 编号 | 验收目标 | 负责模块及具体变化 |
| --- | --- | --- |
| S1 | 相同 C4 页面在换槽后可定位相同历史 | [注意力后端](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py) 删除 Ascend 950 专用 bank 向量路径，使用共享的 `_build_explicit_state_block_table` |
| S2 | 回放能看到当前请求，表对象不变 | 同一后端在建图时预留表，回放时通过 `_refresh_graph_explicit_state_block_tables` 原地更新 |
| S3 | P/D 两端可使用不同的环大小 | [请求映射](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_req_to_token_pool.py) 计算有效行，[传输钩子](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_common_hooks.py) 将行号交给传输层 |
| S4 | 早期架构不重复传 C4 | [状态池](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py)、[静态存储](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/mem_cache/static_kv_storage.py) 和 [Ascend 连接层](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/disaggregation/ascend/conn.py) 明确注册粒度。后两处主要更新说明，沿用已有分流 |
| S5 | 清理失效的请求槽公式 | [公共状态模块](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/python/sglang/srt/mem_cache/deepseek_v4_compress_state.py) 删除 `c4_state_transfer_indices`，同步移除[旧公式测试](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/test/registered/unit/disaggregation/test_disaggregation_wire.py)，用[后端测试](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/test/registered/unit/npu/attention/test_npu_ascend_dsv4_backend.py)覆盖真实映射 |

映射由持有请求表和分配器的对象完成。传输层只消费有序行号及单行字节数，无需了解压缩器内部如何回绕。公共模块不再承担 Ascend 950 专属的请求槽推算，后续调整页面布局可集中在状态池和映射实现。

## 3. 算子接口与执行流程

| 契约 | 旧 Ascend 950 | 当前 Ascend 950 |
| --- | --- | --- |
| 调用入口 | `torch.ops.custom.compressor` | `torch.ops.npu.compressor` |
| `cache_mode=2` 的表 | `[B]`，每个请求一个 bank ID | 连续 `int32[B,W]`，每个元素为本地物理状态行号或占位行 |
| C4 的历史归属 | 由请求槽推导 | 通过 full token 位置、SWA 位置和状态池解析 |
| 图回放 | 更新一维请求槽向量 | 按压缩比原地刷新二维表 |

**兼容性风险**　两代接口的模式编号相同，表的维度和含义都变了。仅凭 `cache_mode=2` 或能够导入算子无法证明版本匹配。上线前必须验证 #989 对应实现与框架成对工作。

```mermaid
flowchart TD
    A[当前请求槽和序列元数据] --> B[计算逻辑位置和有效掩码]
    B --> C{压缩比}
    C -->|C4| D[req_to_token 查询 full 位置]
    D --> E[转换为本地 SWA 位置]
    E --> F[状态池解析物理行]
    C -->|C128| G[由请求和逻辑位置解析物理行]
    F --> H[无效列填占位行]
    G --> H
    H --> I{执行方式}
    I -->|常规执行| J[本次前向按压缩比缓存]
    I -->|图回放| K[复制到捕图时的固定表]
    J --> L[压缩算子读取状态表和状态缓存]
    K --> L
```

### 3.1 表的大小与有效性

设 B 为当前批次行数，r 为压缩比。历史列数 `H = coff × r`。在回放刷新逻辑中 C4 的 `coff=2`，C128 的 `coff=1`。当前输入容量上界和历史列数共同决定表宽。

```text
W          = H + max_input_capacity
capacity_i = cu_seqlens[i+1] - cu_seqlens[i]
pos(i,j)   = start_pos[i] - H + j
valid(i,j) = seqused[i] > 0 且 j < H + capacity_i 且 pos(i,j) >= 0
```

- C4 先将用于索引的逻辑位置限制在请求表的合法列范围，再查 `req_to_token`。这是因为张量索引会在 `torch.where` 选择结果之前执行。上游仍需保证有效位置没有超出真实容量。
- C128 走 `translate_from_req_position_to_state_loc`。两条路径最终都将无效列替换为 `dummy_state_loc`，返回连续的 int32 表。
- `forward_compress` 根据层号和是否为 indexer 选取 `state_cache_3d`。同一次前向按压缩比复用行号表，注意力与索引器各自持有状态数据。复用行号不等于共用状态内容。

### 3.2 图回放的生命周期

捕图时为各压缩比和图规格分配固定表。请求切换、批次重排或命中前缀后，使用本轮的 `req_pool_indices[:bs]` 和序列元数据重新计算，再用 `fixed_table.copy_(...)` 更新内容。直接替换字典里的张量可能使图继续引用旧地址。

单测设置每个槽 16 个位置，选择槽 1，起始位置 8，本轮容量 1。C4 的 8 列历史加 1 列输入得到逻辑位置 0 到 8。在测试的恒等映射下，物理行应为 **16 到 24**。同时断言回放前后是同一个表对象，分别检验内容和生命周期。

## 4. P/D 传输的跨页示例

Ascend 950 的 `StateType.SWA` 承载 SWA KV，`DSV4_C4_STATE` 单独按行注册注意力和索引器的 C4 状态。早期架构仍把 C4 状态随 SWA 页传输。这样即使只有 D 开启多 token 预测（MTP），也不要求两端的环大小相同。

`get_dsv4_c4_state_transfer_rows` 保留上一完整组和当前未满组。长度 L 的传输范围是 `[max(0, L - (4 + L % 4)), L)`。这里回答的是下一次调用需要保留哪些历史。第 3 节的 8 列是建表容量，两者用途不同。

令 L 为 129，页长 128，保留位置 124 至 128。沿用 [PR 单测](https://github.com/sgl-project/sglang/blob/5604b31bde2176322f9a43518d781ef2217b1e6f/test/registered/unit/npu/attention/test_npu_ascend_dsv4_backend.py) 的页面和环参数。

| 逻辑位置 | P 页号，环长 8 | P 状态行 | D 页号，环长 16 | D 状态行 |
| --- | --- | --- | --- | --- |
| 124 | 5 | 44 | 7 | 124 |
| 125 | 5 | 45 | 7 | 125 |
| 126 | 5 | 46 | 7 | 126 |
| 127 | 5 | 47 | 7 | 127 |
| 128 | 9 | 72 | 11 | 176 |

以首行为例，P 端为 `5 × 8 + 124 % 8 = 44`，D 端为 `7 × 16 + 124 % 16 = 124`。跨页后分别跳到 72 和 176。传输按列表顺序一一配对，不能把源端行号当作目标行号，也不能按物理地址重新排序。钩子将本地结果转换为 CPU 上的 int32 NumPy 索引，连接层按各缓冲区的单行大小传输。

## 5. 验收证据与复现

在具备匹配依赖的 SGLang 仓库根目录运行以下定向单测。涉及设备的精度和性能复测另行执行。

```bash
python3 -m pytest -q test/registered/unit/npu/attention/test_npu_ascend_dsv4_backend.py \
  -k 'graph_replay_refreshes_explicit_table_in_place or arch35_payload or pre_arch35_swa_payload'
```

| 范围 | 已有代码证据 | 发布前建议补验 |
| --- | --- | --- |
| S1、S2 | 回放固定表的对象与内容断言 | 同一前缀强制换槽，对比冷算、命中后续算、开图与关图的下一步 logits，记录误差及选中 token |
| S3 | 环长 8 和 16、L=129 的跨页映射 | 检查 L 为 0、1、4、127、128、129，实机验证 P 关闭 MTP、D 开启 MTP |
| S4、S5 | 早期架构的附加 payload 及 SWA 注册粒度断言 | 检查 attention 和 indexer 均传输一次，区分整页与单行字节数，升级时搜索旧辅助函数引用 |

### 5.1 原 PR 的实机记录

[精度截图](https://github.com/user-attachments/assets/4ada57e2-c8cc-4908-b64b-2cbe3372752d) 显示 DeepSeek-V4-Flash-0731 在 GPQA-Diamond 的 198 道题上为 **90.4%**。以下为服务级输出吞吐，均成功完成 50 个请求。变化率按 `(改后 / 基线 - 1) × 100%` 计算。

| 负载 | 基线 tok/s | 改后 tok/s | 单次变化 |
| --- | ---: | ---: | ---: |
| 总输入 2861、总输出 50000，最大并发 16，请求速率不限 | [334.88](https://github.com/user-attachments/assets/4f588080-3290-46ac-bbc4-85d0adb10256) | [341.82](https://github.com/user-attachments/assets/5fce08a1-4110-42ee-985d-c2581d5f2619) | +2.07% |
| 每请求 8192 输入、1024 输出，最大并发 50，2 req/s | [306.33](https://github.com/user-attachments/assets/a20154b7-4506-47b0-932c-16045cfc5218) | [337.43](https://github.com/user-attachments/assets/daa0e87e-c97b-437f-a6c9-ecaf01652656) | +10.15% |

两组截图均未显示吞吐下降。缺少重复轮次、命中比例和误差范围，不能将增幅全部归因于寻址修改。正确性以换槽续算和跨页映射为首要判据。以上为原 PR 材料，未在本文编写时重新跑机。

## 6. 发布、排障与维护

| 现象 | 优先检查 | 处置 |
| --- | --- | --- |
| 启动后首次压缩报接口或维度错误 | 算子包来源、注册命名空间和二维表支持情况 | 停止放量，核对 #989 及实际加载的包 |
| 仅前缀命中后偏差 | 槽变化前后同一逻辑位置的 full、SWA 和状态行 | 用合成请求对照冷算，检查缓存生命周期 |
| 仅图回放异常 | 图规格、表地址、当前有效行及占位列 | 同输入做 eager 对照，检查原地刷新顺序 |
| 仅 P/D 分离异常 | 两端序列长度、逻辑位置顺序、注册粒度及行数 | 对照第 4 节逐行验证，两端物理行号允许不同 |

**交付边界**　通过社区 PR 维护框架和算子接口，业务侧只管理配套版本、启动配置及验收记录。无需改写 openEuler、Triton 或设备驱动。先构建含 #989 的算子并验证 ABI，再用匹配框架启动隔离的 P/D 实例，验证通过后切流。回退时排空在途请求，成对恢复框架和算子，重新初始化缓存并捕图。禁止跨版本直接沿用旧表或旧图。

**依赖审查**　[SGLang](https://github.com/sgl-project/sglang) 采用 Apache-2.0，[sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu) 采用 MIT。发布清单需记录源码提交、构建包哈希、torch_npu 和 CANN 版本，检查适用许可、NOTICE、二进制来源及已知漏洞。内部验证脚本、请求内容、机器地址与权重留在业务环境。诊断使用合成位置和匿名批次号。

**人工与 AI 分工规范**　后端负责人设计并手写状态有效区、环形映射、图生命周期及传输顺序。AI 可辅助整理接口对照表、构造边界样例和生成测试骨架。评审人独立演算跨页行号，禁止用待测实现生成预期值。合入前检查公共模块是否残留旧公式、是否引入重复依赖，按仓库风格统一命名和异常处理。此处规定后续维护流程，不追认历史编码方式。

**同步更新条件**　任何变更涉及 `cache_mode`、压缩比、页大小、MTP 环大小或传输类型时，维护者同步更新第 3 节契约与流程图、第 4 节算例及 S1–S5 验收项。发布记录附上两仓提交、图规格、前缀复用方式和测试原始结果。
