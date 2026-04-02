# 代码分阶段实现说明

> 依据：[asr-design.md](./asr-design.md)（程序设计说明）  
> 版本：v1.3  
> 日期：2026-04-01  
> 语言：Go 1.22+

本文给出 **可执行的研发顺序**：每一阶段有明确交付物、依赖关系与可跳过项，便于排期与里程碑验收。详细接口、张量与流水线语义仍以 **asr-design.md** 为准。

---

## 1. 项目代码目录结构

约定 **配置文件、模型与日志** 与源码分离，便于部署与挂载卷。

| 路径 | 说明 |
|------|------|
| **`config.yml`** | 位于 **项目根目录**，主配置文件（字段与 [asr-design.md §7](./asr-design.md) 一致）；进程启动时默认从此加载，可通过环境变量或 `-config` 覆盖路径。 |
| **`models/`** | **模型与静态资源根目录**（ONNX、`am.mvn`、`tokens`、`config.yaml` 等）；`config.yml` 内 `model.*` 路径建议以 **`./models/...`** 或 **`models/...`** 为前缀，便于相对根目录解析。 |
| **`logs/`** | **日志文件目录**；当配置 `log.output: file` 时，`log.file_path` 指向此目录下文件（例如 `./logs/asr-server.log`）。目录可写入 `.gitignore`，生产环境可挂载为数据卷。 |

**推荐仓库布局示例**（`cmd/`、`internal/` 可按实现微调）：

```
funasr-go/                    # 项目根
├── config.yml                # 主配置（根目录）
├── go.mod
├── go.sum
├── cmd/
│   └── asr-server/
│       └── main.go           # 入口：解析 -config，默认 ./config.yml
├── internal/                 # 应用内部包（与 asr-design §2 组件对应）
│   ├── config/               # 加载与校验 config.yml
│   ├── server/               # HTTP / WebSocket
│   ├── engine/               # EnginePool、ASREngine
│   ├── audio/
│   ├── stream/
│   └── ...
├── pkg/                      # 可选：可复用库
├── models/                   # 模型目录（大文件可不提交仓库，仅保留 README 说明下载方式）
│   ├── speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx/
│   ├── speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx/
│   ├── speech_fsmn_vad_zh-cn-16k-common-onnx/
│   └── punc_ct-transformer_cn-en-common-vocab471067-large-onnx/
├── logs/                     # 运行时日志目录（确保进程可写）
├── docs/                     # 设计说明与本文档
│   ├── asr-design.md
│   └── implementation-phases.md
└── configs/                  # 可选：示例配置；**线上仍以根目录 config.yml 为主**
    └── config.example.yml
```

**说明**：`configs/` 仅作示例或多环境模板时可选；**规范配置文件名**为根目录 **`config.yml`**。热词文件若使用相对路径，建议放在 `configs/hotwords.txt` 或 `models/` 旁并在 `config.yml` 中显式写出（见 asr-design §7 `hotwords.file`）。

---

## 2. 实现原则


| 原则                 | 说明                                                                                             |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| **自上而下分层落地**       | 先打通「配置 + 引擎 + 一条离线路径」，再叠 HTTP/WS、调度与高级能力。                                                      |
| **语音引擎对照 C++**     | 算法与数据流优先对照 FunASR `runtime/onnxruntime/`（见 asr-design §4.0、§4.2），ONNX 调用统一 **onnxruntime_go**。 |
| **对外协议先锁 FunASRX** | HTTP/WebSocket 路径与字段与 **FunASRX `api.md`** 对齐（asr-design §6），避免后期客户端返工。                        |
| **ONNX 边界**         | `ASREngine` 仅持有 Paraformer / VAD / Punc 等 ONNX `Session`；本仓库不加载 WFST LM / ITN 资源（asr-design §1.6）。                            |
| **MVP 可砍项**        | 流式双 ONNX、解码期 WFST/LM（与上游 C++ 对齐时另行接入）、说话人分离、GPU 等可按阶段后置。                                                        |


---

## 3. 阶段总览


| 阶段    | 主题               | 核心交付物                                                                                                                           |
| ----- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **0** | 工程与配置骨架          | `go.mod`、配置加载、日志、健康检查、模型路径校验                                                                                                    |
| **1** | 离线 ASR 内核        | `EnginePool`、`ASREngine`、离线 Paraformer（单 `Session`）、Fbank+CMVN、CTC 贪心                                                           |
| **2** | 音频与 VAD          | `AudioProcessor`（WAV/PCM/FFmpeg）、`FeatureExtractor`、FSMN `DetectVAD`                                                            |
| **3** | 离线管线闭环           | 分段/Punc、标点后分句与结构化输出（`TextAggregator` 或管线内等价逻辑）；**不含** ITN / N-gram 文本校对                                                                      |
| **4** | 离线 HTTP（Thunisoft §6.1） | `OfflineHandler`、`OfflineTask`、`RequestDispatcher` 离线队列、`upload`/`startAsr`/`asrResult`（可选 `asrResults`）、**`message`/`result`/`status`** 信封与 AsrText；内部诊断见 §8、§6.1.5 |
| **5** | 实时 WebSocket     | `WebSocketHandler`、`StreamSession`、`StreamingVAD`、RingBuffer、`RecognitionExecutor`、**流式 Paraformer**（encoder+decoder + 状态，§4.2） |
| **6** | 生产化              | 双队列调度、限流/背压、Metrics、热词合并（§4.9）、引擎坏死剔除                                                                                           |
| **7** | 增强与对齐            | 说话人分离（§10）、（可选）解码期 WFST/LM 与上游对齐、测试页（§6.4）、EP（CPU/CUDA）                                                                            |


各阶段验收：**本阶段交付物可演示或单测通过**；下一阶段仅依赖前序已交付接口，不强制一次做完所有优化。

---

## 4. 阶段 0：工程与配置骨架

**目标**：进程可启动、配置可读、依赖可加载，无完整推理。

**任务**

- 建立模块布局：遵循 **§1 项目代码目录结构**（根目录 **`config.yml`**、**`models/`**、**`logs/`**）。
- 实现配置加载：默认读取 **`./config.yml`**（或 `-config` / 环境变量覆盖），与 asr-design **§7** 字段一致（`server`、`model`、`audio`、`stream`、`vad`、`hotwords`、`log`、`metrics`）；`model.*` 路径指向 **`models/`** 下子目录。
- 集成 **onnxruntime_go** 与本地 **ONNX Runtime** 动态库路径（§1.5）。
- 提供 `GET /health`（或等价）与配置项校验（模型文件存在性、目录结构提示）。
- 日志与基础 `recover` 策略（与 §4.1 坏死引擎策略可后续接入）。

**交付**：空路由可访问；配置错误时明确报错；README 中写清环境变量与模型目录约定。

**不纳入**：具体 `Session.Run`、业务路由。

---

## 5. 阶段 1：离线 ASR 内核（EnginePool + 离线 Paraformer）

**目标**：单线程能从内存 PCM/float 特征跑通 **离线 Paraformer** 转文字（无 VAD、无标点）。

**任务**

- 实现 `EnginePool`：`Get`/`Put`/`Warmup`/`Close`（§4.1）。
- 实现 `ASREngine`：加载 **§1.4 离线** 目录 `model.onnx`、`am.mvn`、`tokens`；**CMVN 必选**（§5.2）。
- 特征：可先接 **Kaldi fbank**（CGO 或纯 Go，与 asr-design §4.4 一致）。
- 解码：**CTC 贪心**（与 §4.2 无 LM 路径一致）；输出字符串。
- 单元测试：固定短音频或 golden 特征向量，断言输出非空、无 panic。

**交付**：`Recognize`（或等价 API）可返回中文识别文本。

**依赖阶段 0**。

**备注**：此阶段可不实现 **解码期 WFST/LM**；热词可先 stub。

---

## 6. 阶段 2：音频管线与 VAD

**目标**：离线可从文件进音，整段或分段送入 ASR。

**任务**

- `AudioProcessor`：WAV/PCM 解码、重采样 16 kHz mono、FFmpeg 可选开关（§4.3）。
- `FeatureExtractor`：与引擎侧 Fbank 参数一致（`frame_length`/`shift`、`n_mels`，§5.2）。
- FSMN-VAD：`DetectVAD` 输出时间段列表；**不切引擎池槽位**逻辑先写在 `ASREngine` 内或独立小封装（§4.2）。
- 简单 **切段策略**：按 VAD 段依次调用阶段 1 的识别，拼接文本。

**交付**：对本地 wav 文件端到端「文件 → 文本」（仍可无标点）。

**依赖阶段 1**。

---

## 7. 阶段 3：离线后处理闭环（标点）

**目标**：离线管线 **ASR → 标点** 可用；标点后分句与结构化字段（时间戳、说话人等）按设计对齐 §1.3。**不**包含上游 FunASR 中的 ITN（`fst_itn_zh`）与解码期 N-gram WFST（见 asr-design §1.6、§13.5）。

**任务**

- CT-Punc：`AddPunctuation` / `PuncRestorer`（§1.5）。
- `TextAggregator` 或管线内等价逻辑：合并多段结果；时间戳若需对齐 §6.1.3 字段，在此阶段可做最小字段填充。

**交付**：离线长音频输出**带标点**的文本；与当前 `internal/pipeline.Offline` 行为一致。

**依赖阶段 2**。

---

## 8. 阶段 4：离线 HTTP API（§6.1）

**目标**：对外 **upload → startAsr → asrResult**（可选 **asrResults**）可用；响应形态符合 **§6.1**（`message` / `result` 字符串 / `status`）；轮询 **`result`** 为 `"0"`、`"1"`、`"-1"` 等。

**任务**

- `OfflineTask`：异步任务 ID、队列、状态机（排队/处理中/完成/失败）。
- `OfflineHandler`：接入 `RequestDispatcher` **离线低优先级队列**（§3.1）。
- 实现路径：`/asr/api/v1/file/upload`、`startAsr`、`asrResult`（及可选 `asrResults`）；**不向客户端返回临时文件绝对路径**；**`audioId`/`taskId` 为不透明 id**。
- 热词：请求体可选 **`hotwords`**（扩展）与 `HotwordManager` **合并**（§4.9）；标准字段 **`author`**、`vprEnable` 等见 §6.1.2。
- 内部 `Err*` 可映射 **E 码** 供日志；**对外**仍以 **`message` + `result:"-1"`** 等与 §6.1 对齐（§6.1.5）。

**交付**：用 curl/Postman 或最小客户端跑通一轮离线转写。

**依赖阶段 3**。

---

## 9. 阶段 5：实时 WebSocket 与流式 Paraformer

**目标**：`GET /asr/api/v1/stream` 可连；二进制 PCM 进、**code:2300** 出（§6.2）。

**任务**

- `WSConnection`：首条文本 **`type:1100`** 鉴权（§6.2.2）；应答 **`code:2100/2101`**；其后仅 **二进制音频**；**无** `headtype` 1300/1400 开停帧；结束以**断开**为主（建议 **5 s 全 0** 尾包，§6.2.6）。
- `RingBuffer` + `StreamingVAD`（独立 VAD Session，不占 Paraformer 池位，§4.6）。
- `StreamSession` + `SessionStateMachine` + `RecognitionExecutor`：**借引擎 → 推理 → 立即归还**（§4.5）。
- **流式 ASR**：实现 **ParaformerOnline** 等价物——**encoder.onnx + decoder.onnx**、**chunk 状态机**、`frame_chunk` 与 **WS 字节块**分离（§4.2）；禁止用离线单 Session 冒充流式。
- 下行适配：`partial`/`final` 等内部类型经适配层序列化为 **§6.2.5**（`code` **`2300`/`2301`**、`msg`、`name`、`sentence_id`、`status_code`、`begin_time`/`end_time`、`text`、`timespan`）；见 asr-design **§4.5**「适配层」说明。

**交付**：麦克风或录播流可看到实时识别；断句与 VAD 参数可配置（§7 `stream`/`vad`）。

**依赖阶段 1（引擎能力）**；可与阶段 4 并行开发，但 **WS 依赖流式引擎** 至少 MVP（可先流式仅 final、无 partial）。

---

## 10. 阶段 6：双队列与生产特性

**目标**：实时优先、离线让路；可观测、可恢复。

**任务**

- `RequestDispatcher`：实时队列高优先级、离线低优先级；超时与拒绝策略（§4.8）。
- `EnginePool`：`PutWithCheck`、坏死剔除、异步重建（§4.1）。
- `Metrics`：Prometheus 或等价；关键延迟与队列深度。
- 热词：文件热载、`reload_interval`、限额与脱敏（§4.9）。

**交付**：压测脚本或简单并发下指标可用；单引擎故障不拖垮进程。

**依赖阶段 4 + 5**。

---

## 11. 阶段 7：增强能力（可并行）

按产品优先级选做，无严格顺序。


| 能力                  | 设计章节       | 说明                                      |
| ------------------- | ---------- | --------------------------------------- |
| 说话人分离               | §10        | ECAPA ONNX + 在线聚类；与标点并行策略 §4.5          |
| 解码期 WFST/LM 与上游对齐 | §4.2、§13.5 | 若产品需要，在 `Recognize` 路径接入 `wfst-decoder` 等价逻辑；当前代码为 CTC 贪心并文档化差异 |
| 测试页                 | §6.4       | `GET /test`、无密钥、仅调试                     |
| GPU / 量化            | §1.5、§7    | `execution_provider`、量化模型文件名            |
| 标点异步                | §4.5       | `punc_corrected` 推送                     |


---

## 12. 风险与依赖项


| 风险                      | 缓解                                                             |
| ----------------------- | -------------------------------------------------------------- |
| **流式 Paraformer 复杂度高**  | 严格按 §4.2 与 C++ `paraformer-online.cpp` 分步移植；先 final 再 partial。 |
| **与官方全链路差异** | 本仓库未集成 WFST LM / ITN；若需完全一致须另行开发或引入资源（§1.6、§13.5）。                                |
| **内部 ServerMsg 与 §6 混用** | 对外仅 **§6.2** JSON；内部 `ready`/`partial`/`final` 须经适配层映射，不直接透出。        |
| **模型未下载全**              | 阶段 1 前校验 `decoder.onnx` 等路径（§7 `paraformer_online`）。           |


---

## 13. 文档与代码同步

- 实现过程中若调整配置键或阶段划分，**同步更新** `asr-design.md` §7 与本文 **§3 阶段表**。
- 每个阶段结束建议补充：**该阶段涉及的包路径、主要类型名、如何跑通 demo**，便于接手与审计。

---

## 14. 参考索引


| 主题            | 文档位置                 |
| ------------- | -------------------- |
| 项目目录、`config.yml`、`models/`、`logs/` | 本文 §1              |
| 总体架构与数据流      | asr-design §1        |
| 组件清单          | asr-design §2        |
| C++ 借鉴与引擎细节   | asr-design §4.0–§4.2 |
| 对外 HTTP/WS 接口 | asr-design **§6**（离线 §6.1 · 实时 §6.2） |
| 配置示例          | asr-design §7        |
| 错误与码表         | asr-design §8        |
| 与 FunASR 行为对齐 | asr-design §13.5     |


