# 推理资源池化设计（VAD / ASR / Punc / Speaker）

> 依据：[asr-design.md](./asr-design.md) 总体架构；本文描述 **VAD、标点、说话人与 ASR 统一池化** 的目标形态与配置约定。  
> 状态：设计说明（实现以代码为准）  
> 日期：2026-04-14

---

## 1. 背景与目标

### 1.1 问题

ONNX Runtime 的 `InferenceSession` / `DynamicAdvancedSession` 对 **同一会话上的并发 `Run`** 通常需要调用方保证互斥或使用多会话并行。当前实现中：

- **ASR** 已通过 `internal/engine.Pool`（`model.asr_pool_size`）池化。
- **标点** 使用全局互斥保护单会话，多任务时推理 **串行**。
- **VAD**（离线 `FsmnVAD` 与实时 `WSVAD` 已拆为两套会话）在各自实例上仍可能被多 goroutine 并发调用，存在正确性与吞吐隐患。
- **说话人** 单 `Engine` 多任务并发 `Embed` 时同样需要会话级隔离或串行化。

### 1.2 目标

1. **VAD、Punc、Speaker 分别池化**：每池维护多个独立 ORT 会话，大小 **可配置**。
2. **统一资源模型**：无论 **离线转写** 还是 **实时语音转录**（WebSocket 等），推理阶段均通过 **获取 → 使用 → 归还** 从池中取得 **VAD、ASR、Punc、Speaker** 能力（Speaker 在关闭或未启用时可为空操作或跳过）。
3. **可观测与可控**：池容量、**请求等待队列长度**、获取/归还策略、等待超时、预热与健康检查可与 ASR 池对齐；避免因任务取消或超时仍长期占用槽位（见 §5）。

---

## 2. 设计原则

| 原则 | 说明 |
|------|------|
| **会话隔离** | 池中每个槽位对应 **一个独立加载的 ONNX 会话**（及该会话依赖的辅助对象，如 fbank、词表句柄），不在多个 goroutine 间共享同一会话的 `Run`。 |
| **借还语义** | `Get(ctx)` 在槽位可用前可排队，排队深度受 **§5** 约束；`Put` 归还；`Close` 销毁全部会话。禁止长生命周期占槽。 |
| **与业务状态分离** | **说话人聚类状态**（`TaskAssigner` / `OnlineCluster`）属于 **单次转写任务**，不放入池中；池中仅提供 **声纹嵌入推理能力**（`Engine`）。每任务仍 `NewTaskAssigner()`，从池中 **临时借用** `Engine` 调用 `Embed` 后归还。 |
| **实时与离线共用池** | 不维护两套独立池（除非后续实测有隔离需求）；通过 **可配置池深** 覆盖峰值（离线并发槽 + 活跃 WS 连接上的推理重叠）。 |
| **降级路径** | 某组件未配置模型或加载失败时，该池可为空或退化为 no-op（与当前「无 VAD 整段识别」「无标点直通」等行为一致）。 |

---

## 3. 池化对象与职责

### 3.1 四类池（能力矩阵）

| 池 | 池中对象（建议命名） | 职责 |
|----|----------------------|------|
| **VAD** | `*vad.FsmnVAD`（或薄包装 `VADHandle`） | 整段/分块语音活动检测；离线 `DetectSegments`、实时按 flush 策略切段（流式 YAML 与离线 YAML 若不一致，可实现为 **两种构造参数共池** 或 **子池**，见 §6.2）。 |
| **ASR** | `*engine.ASREngine` | 已有 `engine.Pool`，配置项为 `model.asr_pool_size`（旧键 `num_workers` 仍兼容解析）。 |
| **Punc** | `*text.PuncEngine` 或包装 `PuncHandle` | 文本标点恢复；可移除仅靠 `PuncRestorer.mu` 的全局串行，改为池内并行。 |
| **Speaker** | `*speaker.Engine` | 声纹嵌入；`TaskAssigner` 在任务内持有聚类状态，调用时 `Get` → `Embed` → `Put`。 |

### 3.2 依赖关系

- 四池 **相互独立**，无编译期硬依赖；流水线顺序仍为：**解码 PCM → VAD 切段 → ASR → Punc →（可选）Speaker 嵌入 + 聚类 → 输出**。
- 同一音频段上 **ASR 与 VAD 不得共用同一会话对象**（本来就是不同模型）；顺序上可先 VAD 再 ASR，或实时路径中分段交替使用各自池。

---

## 4. 配置设计

建议在 **`model`** 下与 `asr_pool_size` 并列配置；仓库根目录 **`config.yml`** 已包含同名字段，解析与 **0 的语义** 见 `internal/config/pools_resolve.go`（`EffectiveAsrPoolSize`、`ResolvedVadPoolSize` 等）。

### 4.1 字段与示例（与仓库 config.yml 一致）

```yaml
model:
  asr_pool_size: 4

  # 离线 VAD / 实时 VAD / 标点 / 说话人 池大小；未单独设置时与 asr_pool_size 同量级。
  vad_pool_size: 0
  vad_stream_pool_size: 0
  punc_pool_size: 0
  speaker_pool_size: 0

  pool_acquire_timeout: 30s
  pool_wait_queue_max: 0
```

### 4.2 默认值规则（实现：`pools_resolve.go`）

| 字段 | 为 0 或未设置时 |
|------|-----------------|
| `asr_pool_size` | 与 `engine.Pool` 一致：`max(1, runtime.NumCPU())`；若仅配置弃用键 `num_workers` 则沿用其值 |
| `vad_pool_size` | `EffectiveAsrPoolSize()`（与解析后的 ASR 池容量同量级） |
| `vad_stream_pool_size` | 若 `vad_pool_size>0` 则与其相同，否则同 `EffectiveAsrPoolSize()` |
| `punc_pool_size` | `EffectiveAsrPoolSize()` |
| `speaker_pool_size` | `max(2, EffectiveAsrPoolSize()/2)` |
| `pool_acquire_timeout` | `30s` |
| `pool_wait_queue_max` | `64` |

**说明**：显式设置各 `*_pool_size` 可固定内存上限；生产环境应按 **内存预算** 与 **实测 QPS** 调参。

### 4.3 校验

- 各 `*_pool_size` 若设置，建议 **≥ 1**；若模型未启用（如无 speaker），对应池可为 0 槽且不创建会话。
- 可选：`vad_pool_size + 实时最大会话数` 的上限告警写入日志（防止配置过小导致长等待）。
- `pool_wait_queue_max`：建议 **≥ 调度并发 × 每任务峰值并行段数** 的量级，且 **有上界**；过大等于允许无界排队，拖垮延迟与内存（每个等待者占一个 goroutine 栈）。

---

## 5. 请求队列长度与获取 / 归还策略

本节解决两类问题：**（1）** 等待槽位者过多时的反压；**（2）** 业务已超时或取消的任务 **长期占用池中会话**，导致健康任务饿死。

### 5.1 队列与「池」的分层

| 概念 | 含义 |
|------|------|
| **池容量**（`asr_pool_size` / 其它 `*_pool_size`） | 已创建并可同时借出的 **ORT 会话个数**，即「同时最多几路推理」。 |
| **请求等待队列** | 调用 `Get` 时若槽位已满，调用方 **阻塞等待**；等待中的 goroutine 构成逻辑队列。需对 **等待者数量** 设上限，即 **池外等待队列最大长度**（配置 `pool_wait_queue_max`，可按池分字段，见 §4.1）。 |
| **不排队与有界排队** | **0 或关闭**：行为可与当前 `select` on channel 一致（仅受 goroutine 数量自然限制），不推荐生产。**正整数**：超过则 `Get` 立即返回 `ErrPoolBusy`（或包装为 HTTP 503），由上层降级或重试。 |

实现上可用 **带缓冲的「门票」channel**、**信号量 + 计数器**，或 **TryAcquire + 阻塞队列**；关键是 **等待者计数 ≤ `pool_wait_queue_max`**，且 **`ctx` 取消时从等待队列中脱出**。

### 5.2 获取策略（Get）

| 策略 | 说明 |
|------|------|
| **必须带 `context.Context`** | `Get(ctx)` 在 `ctx.Done()` 时返回错误，调用方 **不得** 假定一定能拿到槽位；取消离线任务、WS 断开、业务超时时，等待中的 goroutine 应 **立即退出等待**，不占等待队列名额（实现上：`select` 同时监听 `ctx.Done()` 与槽位可用）。 |
| **槽位等待超时** | 配置 `pool_acquire_timeout`（或与调用方传入的 `ctx` 截止时间合并）：仅约束 **排队等到有空槽** 的时间，**不包含** 拿到槽位之后的推理耗时。 |
| **队列满** | 当等待者已达 `pool_wait_queue_max`，新请求 **快速失败**（`ErrPoolSaturated`），避免无限堆积 goroutine。 |
| **公平性** | 默认 **FIFO** 即可；无需随机或优先级（除非后续为实时单独开优先级队列）。 |

### 5.3 归还策略（Put）

| 策略 | 说明 |
|------|------|
| **成对使用 defer** | `Get` 成功后立刻 `defer pool.Put(h)`（或 `Put` 包装为闭包），保证 **return / panic** 路径必归还，避免泄漏槽位。 |
| **正常路径** | 推理成功后将 **原会话原样** 放回可用队列，供下次 `Get`。 |
| **损坏或不可信会话** | 若某次 `Run` 判定会话已损坏（ORT 报错且不可恢复），**不得** 将同一对象放回可用池：应 **销毁** 该会话并 **异步补建** 或 **减少可用计数**，避免把坏实例反复分给其他任务。 |
| **禁止长期占槽** | 禁止在「持有池对象」期间执行 **与本次推理无关的长阻塞**（例如等待用户输入、跨阶段锁）；池对象只应用于 **短生命周期** 的推理调用（见 §5.4）。 |

### 5.4 避免任务超时后长期霸占池槽

**典型故障**：业务层 `context` 已因 **offline_task_timeout** 或客户端断开而取消，工作 goroutine 仍在执行 ONNX 推理，或 **已 Get 但未 Put**，导致槽位长时间被占用，其它任务无法获得会话。

| 手段 | 说明 |
|------|------|
| **细粒度借还** | 每个池对象 **只覆盖单次推理或极短临界区**（例如：一次 `DetectSegments`、一段 `RecognizePCM`、一句 `AddPunctuation`、一次 `Embed`）。**禁止**「整个离线任务从解码到结束只 Get 一次 ASR/VAD」这种长生命周期占槽。 |
| **ctx 贯穿** | 推理 API（`RecognizePCM`、`DetectSegments`、`AddPunctuation`、`Embed` 等）均接收 `ctx`；在调用 ORT `Run` **前后** 检查 `ctx.Err()`。注意：底层 ORT 未必支持中断正在执行的 `Run`，但可在 **排队等槽**、**分片边界** 处尽快退出，并 **尽快 Put**。 |
| **超时分层** | **等槽超时**（`pool_acquire_timeout` / ctx）与 **任务总超时**（如 `audio.offline_task_timeout`）分离：任务已取消时，不应再长时间卡在等槽；已拿到槽位若任务已取消，**优先在 Run 前放弃** 并 Put，避免无效占用。 |
| **与调度器一致** | `Dispatcher` 释放离线槽、WS 连接 teardown 时，应保证关联的推理路径收到 **cancel**，最终走到 `Put`（依赖 `defer` + ctx 传播）。 |
| **可观测** | 指标建议：`pool_in_use`（当前借出数）、`pool_waiters`（等待数）、`pool_acquire_wait_seconds`（排队耗时）、`pool_lease_seconds`（借出到归还耗时）。对 `pool_lease_seconds` 异常大打点 WARN，便于发现 **忘记 Put** 或 **占槽过长**。 |

### 5.5 与「线程」表述的说明

Go 运行时中池对应的是 **ORT 会话与 goroutine**，没有单独「池线程」。文档中的 **霸占** 指 **长时间占用池中的一个会话槽位**（使可用并发度下降），而非 OS 线程。若 ORT 使用线程池执行算子，会话级隔离仍通过 **不共享同一会话** 保证。

---

## 6. 离线转写路径

### 6.1 流程

1. 任务进入 `pipeline.Offline`（或等价）后，对 **整段或按策略**：
   - `vadPool.Get` → `DetectSegments` → `vadPool.Put`
2. 对每个 VAD 段（可与现有 `segmentConcurrency` 结合）：
   - `asrPool.Get` → `RecognizePCM` → `asrPool.Put`
3. 每段文本：
   - `puncPool.Get` → `AddPunctuation` → `puncPool.Put`
4. 每段 PCM（若启用 speaker）：
   - `spkPool.Get` → `Engine.Embed` → `spkPool.Put`，聚类更新在 `TaskAssigner` 内完成。

**并发**：段级 ASR 并行时，每个 goroutine 独立 **Get/Put** 各池实例，互不共享会话。

### 6.2 离线 VAD 与实时 VAD 的 YAML/流式差异

当前工程存在 **离线 `NewFsmnVAD`** 与 **流式 `NewFsmnVADStream`**（YAML 补丁不同）。池化可选策略：

- **策略 A（推荐先实现）**：两个池 `vad_offline_pool` / `vad_stream_pool`，配置项 `vad_pool_size` 可同时作用于二者或拆成 `vad_offline_pool_size`、`vad_stream_pool_size`。
- **策略 B**：同一 `FsmnVAD` 类型，仅在构造时区分流式/非流式，若 ORT 图一致仅配置不同，需验证是否可合并为单池（一般 **不推荐** 混用不同 `ApplyStreamVADYAML` 的会话）。

设计文档以 **策略 A** 为默认叙述：实时与离线 **各自池化**，尺寸可分别配置。

---

## 7. 实时语音转录路径（WebSocket）

### 7.1 流程

1. **连接建立**：不强制「每连接永久占有一个 VAD」；推荐 **按 flush/segment 边界** `vadPool.Get` → 检测/切段 → `Put`，与离线一致，提高池利用率。
2. **每句/每段 ASR**：`asrPool.Get` / `Put`（与线上一致）。
3. **标点**：`puncPool.Get` / `Put`。
4. **说话人**（若产品要求在实时中输出）：同离线，`spkPool` + 每连接一个 `TaskAssigner`（或每会话聚类状态表）。

### 7.2 与 `Dispatcher` 的关系

现有 `dispatcher.Dispatcher` 可对离线/实时槽位限流；池化后，**槽位不足**与 **池空阻塞** 是两层限制：  
- 调度器限制「同时跑多少任务」；  
- 池限制「同时有多少路 ORT 推理」。  

设计目标：**池深 ≥ 调度并发上限 × 每任务峰值占用**，避免无谓阻塞（可通过监控 `pool wait` 时间调参）。

---

## 8. 生命周期与运维

| 阶段 | 行为 |
|------|------|
| **启动** | 按配置 `Warmup` 各池（可与 ASR 一样预填 channel），失败则记录错误并降级。 |
| **运行** | `Get`/`Put` 日志级别 Debug；可选 Prometheus 指标：池占用数、等待时间、归还失败次数。 |
| **关闭** | 与 `EnginePool.Close` 类似：标记关闭、清空 channel、销毁所有会话；顺序可与现有 `application` 关闭链一致。 |

---

## 9. 内存与容量规划

- 每类池 **副本数 × 单会话内存** 为粗算上限；VAD/Punc/Speaker 通常小于 Paraformer，但四池相加仍可能显著超过「仅 ASR 池」时代。
- 建议文档化：**单会话估算方法**（ORT 权重 + 运行时工作区）与 **推荐 `*_pool_size` 上限**，便于部署手册引用。

---

## 10. 实现顺序建议

1. 抽象 **`internal/pool` 泛型或接口**（`Get`/`Put`/`Close`/`Warmup`），复用 `engine.Pool` 逻辑，减少四套重复代码。  
2. **Speaker 池** + `Embed` 路径改造（聚类仍在任务侧）。  
3. **Punc 池**，替换 `PuncRestorer` 内全局锁为池借还（保留无 ONNX 时的直通）。  
4. **VAD 池**（先离线池，再实时池），与 `main.go` 中单独 `WSVAD` 单例解耦。  
5. 配置加载、默认值、`config.yml` 示例与 **asr-design.md §7** 交叉引用更新。  

---

## 11. 与本文档相关的代码锚点（当前仓库）

| 组件 | 现状参考 |
|------|----------|
| ASR 池 | `internal/engine/pool.go` |
| 离线流水线 | `internal/pipeline/offline.go` |
| 标点互斥 | `internal/text/punc.go`（`mu`） |
| 说话人 | `internal/speaker/service.go`、`engine.go` |
| VAD | `internal/vad/fsmn_vad.go`；实时与离线分离见 `internal/app/app.go`（`WSVAD` 注释） |
| 离线并发 | `internal/dispatcher/dispatcher.go`、`internal/offline/worker.go` |

---

## 12. 修订记录

| 日期 | 说明 |
|------|------|
| 2026-04-14 | 初稿：VAD/Punc/Speaker 池化与统一借还模型、配置草案、离线与实时路径、实现顺序。 |
| 2026-04-14 | 增加 §5：请求等待队列长度、`Get`/`Put` 策略、防止超时任务长期占槽；章节顺延。 |
