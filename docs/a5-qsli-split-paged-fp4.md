# Ascend A5 上的 QSLI 分页 FP4 索引缓存复用设计

| 评审项 | 内容 |
| --- | --- |
| 需求编号 | AR-QSLI-01 · 算子接口扩展 |
| 适用范围 | DeepSeek-V4.1，Ascend A5，分页稀疏索引 |
| 实现基线 | [sgl-kernel-npu #1093](https://github.com/sgl-project/sgl-kernel-npu/pull/1093) 已合入，本文按 [5ec7c39](https://github.com/sgl-project/sgl-kernel-npu/commit/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870) 记录 |
| 下游接入 | [SGLang #53222](https://github.com/sgl-project/sglang/pull/53222) 负责框架侧调用和缓存复用 |

**交付目标**　让量化稀疏索引算子 QSLI 直接读取量化索引算子 QLI 已有的分页 K 和量化尺度。调用方沿用同一张页表，旧的合并记录仍可使用。选择哪种存储格式只影响候选块的读取，候选集和 TopK 的语义保持一致。

## 1. 需求来源与边界

QLI 与 QSLI 都要读取索引 K。QLI 所用的每行 128 个 FP4 值占 64 字节，另有 4 字节 E8M0 尺度。框架可以分别管理两块内存。旧 QSLI 分页入口要求把 8 行的 K 放在前面、8 行的尺度放在后面，形成连续的 544 字节记录。两者数据量相同，内存顺序不同，单靠改变张量视图无法把两个独立地址变成一段连续记录。

如果在解码端维持额外副本，每次新增、复用或回收页面都要协调两份数据的可见性。如果临时拼接，又会在算子前增加读写。选择在算子搬入片上统一缓冲区（UB）时组合当前候选块，仅让读取层了解两种格式。

| 编号 | 调用方需要的能力 | 可检查的验收条件 |
| --- | --- | --- |
| Q1 | 直接消费已有索引页 | K 与尺度共用物理页号，允许两个页跨度不同，无需调用方构造整页合并副本 |
| Q2 | 旧模型继续运行 | 省略 `descale_k` 的合并分页输入继续可用，TND 契约不变 |
| Q3 | 稀疏索引结果正确 | 不返回候选集外、越界或重复位置，尾块无效行不参与排名 |
| Q4 | 可部署、可诊断 | 非法格式在进入设备计算前暴露，预编译区分两种分页布局 |

**范围限制**　只处理 index K 和对应尺度。注意力主 KV、滑动窗口（SWA）KV、压缩状态和 P/D 网络协议不在改动范围内。框架能否移除副本取决于下游接入。不能据此推导 P 到 D 的总传输字节减半。

## 2. 接口契约

调用 [quant_sparse_lightning_indexer_dsl](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_sparse_lightning_indexer_dsl.py) 时沿用已有参数。下表中 P 为物理页数，S 为每页行数，K 为 TND 总行数。分页路径每 8 行组成一个完整存储块，末尾可见长度可以不足 8。

| `layout_k` | `k`，UINT8 | `descale_k` | 解释 |
| --- | --- | --- | --- |
| `PA_BBND` | `[P,S/8,544]` | 省略或 `None` | 前 512 字节为 K，后 32 字节已含尺度 |
| `PA_BBND` | `[P,S,1,64]` | `[P,S,1,2,2]` 或 `[P,S,1,4]` | 由同一页表找到两个张量中对应的行 |
| `TND` | `[K,1,64]` | `[K,1,2,2]` | 保留已有非分页调用方式 |

在分页入口，`split_pa = descale_k is not None`。尺度可以是 `torch.uint8` 或 `torch.float8_e8m0fnu`，按原始字节解释。尺度用于恢复量化数值，查页使用的是 `block_table`。调用方只需把已有分离 K 传给 `k`，把配套尺度传给 `descale_k`，保持查询、候选、长度和元数据一致。输出仍为原接口的索引及按需返回的分值。

| 输入异常 | 处理与定位 |
| --- | --- |
| 合并记录又传入尺度，或分离 K 未传尺度 | 进入与维度不匹配的分支，抛出 `ValueError`。同时检查两个参数 |
| 尺度页数、行数或每行字节数不符 | `ValueError`。核对同一缓存池对应关系 |
| 尺度类型不受支持 | `TypeError`。检查原始 E8M0 编码，避免直接数值转换 |
| 分离输入与 Q 不在同一设备，或页内不满足布局要求 | 检查设备与页内连续性。页间可以有填充，不承诺支持任意转置 |
| 合法形状却选错位置 | 核对有效候选长度、逻辑到物理页映射及尺度版本。形状校验无法识别过期的页表 |

## 3. 模块协作与关键算法

```mermaid
flowchart TD
    A[调用方提交候选块和可见长度] --> B{K 布局}
    B -->|TND| C[原非分页路径]
    B -->|PA_BBND| D{传入 descale_k}
    D -->|否| E[按原记录地址读取 544 字节]
    D -->|是| F[校验 K 和尺度并映射物理块]
    F --> G[按各自页跨度读取 512 和 32 字节]
    G --> H[UB 内同一候选块记录]
    E --> H
    H --> I[原有打分与可见长度掩码]
    I --> J[TopK 索引及可选分值]
```

### 3.1 一次候选读取的地址推导

设每页块数 `D = S / 8`，候选逻辑块号为 `c`。先算 `logical_page = c // D` 和 `block = c % D`。有页表时按批次获得 `page = block_table[batch, logical_page]`，无页表时沿用逻辑页号。下式的两个 stride 都以字节计。

```text
K 起点     = base_k     + page × stride_k     + block × 512
尺度起点  = base_scale + page × stride_scale + block × 32
UB 记录    = [0,512) 存 K， [512,544) 存尺度
```

以单测中的填充方式为例，S 为 64，K 的底层每页有 72 行，尺度有 80 行。取第一个批次的候选块 2，逻辑页 0 映射到物理页 4。K 偏移为 `4 × 4608 + 2 × 512 = 19456`，尺度偏移为 `4 × 320 + 2 × 32 = 1344`。若直接按可见的 64 行推算页跨度，即使页号正确也会读错。

### 3.2 实现分工

| 模块 | 单一职责与设计约束 |
| --- | --- |
| [公共接口](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/python/sgl_kernel_npu/sgl_kernel_npu/operators/indexer/quant_sparse_lightning_indexer_dsl.py) 与 [中文](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/docs/api/zh/operators/indexer/quant_sparse_lightning_indexer_dsl.md)、[英文](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/docs/api/en/operators/indexer/quant_sparse_lightning_indexer_dsl.md) 文档 | 通过可选参数扩展，调用端无需引入新的算子名或全局开关 |
| [CANNBot-DSL 实现](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/python/sgl_kernel_npu/sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_sparse_lightning_indexer.py) 的地址准备 | 合并路径使用字节地址，分离路径保存物理块编号。按编号范围选取 32 或 64 位表示，避免把某个张量的字节偏移强加给另一个张量 |
| `QsliVector0._copy_split_blocks` | 页表可缓存时复用已处理子块与配对顺序的编号。长表或无表时从候选重新定位。分两次复制进同一块 UB，再交给已有计算段 |
| `_get_compiled_fused_runner` | 用 `split_pa` 区分编译变体。合并路径的辅助参数为地址，分离路径为具有独立页跨度的尺度张量。预编译枚举两种 PA 变体 |
| [Torch 参考实现](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/indexer/indexer_utils.py) | 合并记录拆开，分离尺度归一为每行 2×2。提供可读的对照逻辑，避免把设备搬运细节复制到参考计算 |

尾块按完整块搬运，由打分掩码裁掉超出可见长度的位置。无效候选填充不得成为有效输出。设备实现和参考实现各自负责数据访问，公共边界只约定可观察结果，后续更换搬运策略无需改调用者。

## 4. 验收与性能评估

在安装匹配的算子包及 CANNBot-DSL 的 A5 环境中，从算子仓库根目录执行 [测试文件](https://github.com/sgl-project/sgl-kernel-npu/blob/5ec7c39d20210d69fc2b2a2928a53b2c59f1c870/tests/python/operators/indexer/test_quant_sparse_lightning_indexer_dsl.py)。

```bash
python3 -m pytest -q tests/python/operators/indexer/test_quant_sparse_lightning_indexer_dsl.py
```

| 对应需求 | 现有用例或追加验证 | 判据 |
| --- | --- | --- |
| Q1、Q2、Q3 | `(rows,length)` 分别为 `(1,4096)`、`(6,4096)`、`(1,0)`，每组覆盖 packed 和 split，共 6 例 | 覆盖 decode、静态验证和空键。核对数量、唯一性、候选合法性、分值及无效值 `-inf` |
| Q1、Q3 | 页表宽 3、2049 两例，序列长度 139、67，页序打乱，包含零候选、倒序候选和独立填充 | 短表和长表均通过参考校验，最后不足 8 行的块不越界 |
| Q4 | 建议追加错误 dtype、设备、shape、预编译冷启动及大地址边界 | 按接口拒绝错误输入，两种编译变体可交替调用 |

[PR 验证记录](https://github.com/sgl-project/sgl-kernel-npu/pull/1093) 报告 A5 上 8 个算子用例通过，集成的 A5 PD 环境 GPQA Diamond 为 **90.4%**。该分数反映整套系统表现。单测使用构造输入，不能替代对真实数据分布的验证。

**性能决策**　每块有效载荷仍是 544 字节，分离路径多一次独立寻址和搬运。若旧方案为全部 P 页额外维护完整副本，仅该副本的理论载荷为 `P × S × 68` 字节，实际节省取决于下游分配和对齐。建议固定查询、候选、页序和种子，交替测两种布局的热态中位数及 P95，另测包含重排、同步和缓存写入的端到端吞吐及峰值显存。现有用例未设性能通过阈值，不能以 8 例通过宣称提速。

## 5. 社区交付与维护

- **依赖边界**　变更位于 MIT 许可的 sgl-kernel-npu 公开接口、DSL、参考实现、文档和测试。SGLang 下游通过算子接口接入。无需修改 openEuler、Triton 或私有调度逻辑。业务仓仅保留版本锁定、部署和验收配置。
- **升级顺序**　先部署支持两种布局的算子，使用原调用做冒烟验证，再切换下游。旧算子配新调用不可依赖。回退时先恢复能提供合并记录的框架与缓存，重启清空旧视图，之后再按需回退算子包。
- **合规与安全**　发布时复核 [仓库许可](https://github.com/sgl-project/sgl-kernel-npu) 和依赖清单，保留适用声明。独立核查 CANN、DSL 和二进制包的授权与漏洞信息。锁定包哈希，隔离可写编译缓存。页表和有效长度由可信缓存管理器生成，调试记录形状和跨度即可。
- **人工与 AI 分工规范**　算子负责人手写并复核地址单位、候选重排、尾块掩码与设备拷贝。AI 可草拟文档、参数化用例和接口样板。人工对照签名逐项核验，独立手算带填充样例，清理重复分支和新依赖，统一中英文术语及格式。该规范用于后续维护，历史分工以评审记录为准。
- **变更同步**　修改每块行数、尺度编码、页跨度约束或 runner 参数时，同一变更同步更新接口、两种实现、预编译枚举、双语文档、流程图和 Q1–Q4 矩阵。评审保留提交号、包版本、设备型号及测试报告，便于复现。
