# FunASR ASR 服务端 — 详细程序设计说明

> 版本：v1.21  
> 日期：2026-04-01  
> 语言：Go 1.22+  
> 推理引擎：**onnxruntime_go** 驱动 **ONNX Runtime**（神经网络，§1.5）。**本仓库实现**为 **CTC 贪心 ASR → 标点**；**不加载**解码期 N-gram WFST/LM（如 `speech_ngram_lm_zh-cn-ai-wesp-fst`）与 **ITN**（如 `fst_itn_zh`），与上游 FunASR C++全链路差异见 **§1.6、§13.5**。语音引擎与 **`runtime/onnxruntime`（C++）** 仍可按 **§4.0、§4.2** 对照映射。  
> **实现借鉴**：语音引擎相关 **Go 代码实现可直接对照** FunASR 仓库 `**runtime/onnxruntime/`** 下 **C++ 源码**编写（算法与数据流平移，API 用 onnxruntime_go），详见 **§4.0**。  
> 审查来源：ChatGPT + Gemini Pro  
> 能力对标：FunASR 全能力（ASR + VAD + 标点 + 说话人分离）  
> 对外 HTTP/WS：离线 `**/asr/api/v1/file/*`** 与 **《音频文件识别》**（Thunisoft）一致（§6.1）；实时 WebSocket `**/asr/api/v1/stream`** 与 **《实时流音频识别》**（Thunisoft）**字段与交互完全一致**（§6.2）

---

## 目录[接口标准](#6-接口标准)

1. [总体架构](#1-总体架构)（[§1.5 ONNX / onnxruntime_go](#15-onnx-运行时onnxruntime_go) · [§1.6 本仓库与上游差异（WFST / ITN）](#16-本仓库与上游差异wfst--itn)）
2. [核心组件](#2-核心组件)
3. [组件关系与协作](#3-组件关系与协作)
4. [组件实现细节](#4-组件实现细节)（§4.0：可借鉴 FunASR C++）
5. [数据格式标准](#5-数据格式标准)
6. [接口标准](#6-接口标准)（离线：《音频文件识别》· 实时：《实时流音频识别》· [§6.4 测试页面](#64-测试页面)）
7. [配置规范](#7-配置规范)
8. [错误处理规范](#8-错误处理规范)
9. [性能与扩展](#9-性能与扩展)
10. [说话人分离](#10-说话人分离)
11. [Pipeline 并发模型](#11-pipeline-并发模型)
12. [分句策略](#12-分句策略)
13. [与 FunASR 能力对齐](#13-与-funasr-能力对齐)

---

## 1. 总体架构

### 1.1 分层架构

系统采用四层架构，自上而下为：

```
┌──────────────────────────────────────────────────────────────┐
│                    接入层 (Gateway Layer)                     │
│                                                              │
│   ┌─────────────────┐         ┌──────────────────────────┐   │
│   │   HTTP Server    │         │   WebSocket Server        │   │
│   │   :8080          │         │   WS /asr/api/v1/stream   │   │
│   └────────┬─────────┘         └──────────┬───────────────┘   │
└────────────┼──────────────────────────────┼───────────────────┘
             │                              │
┌────────────┼──────────────────────────────┼───────────────────┐
│            ▼         会话/调度层          ▼                    │
│                                                              │
│   ┌─────────────────┐   ┌──────────────────────────────┐     │
│   │  OfflineTask    │   │   StreamSessionManager       │     │
│   │  (一次性任务)    │   │   (长连接会话管理)            │     │
│   └────────┬────────┘   └──────────┬───────────────────┘     │
│            │                       │                          │
│   ┌────────▼───────────────────────▼───────────────────┐     │
│   │              RequestDispatcher                     │     │
│   │         (双队列调度：实时优先 + 离线)                │     │
│   └──────────────────────┬────────────────────────────┘     │
│                          │                                   │
└──────────────────────────┼───────────────────────────────────┘
                           │
┌──────────────────────────┼───────────────────────────────────┐
│                    推理层 (Inference Layer)                   │
│                          │                                   │
│   ┌──────────────────────▼────────────────────────────┐      │
│   │                 EnginePool                         │      │
│   │  ┌──────────┐ ┌──────────┐ ┌──────────┐           │      │
│   │  │ Engine 0 │ │ Engine 1 │ │ Engine N │  ...      │      │
│   │  │ ┌──────┐ │ │ ┌──────┐ │ │ ┌──────┐ │           │      │
│   │  │ │Para- │ │ │ │Para- │ │ │ │Para- │ │           │      │
│   │  │ │former│ │ │ │former│ │ │ │former│ │           │      │
│   │  │ ├──────┤ │ │ ├──────┤ │ │ ├──────┤ │           │      │
│   │  │ │ VAD  │ │ │ │ VAD  │ │ │ │ VAD  │ │           │      │
│   │  │ ├──────┤ │ │ ├──────┤ │ │ ├──────┤ │           │      │
│   │  │ │Punc  │ │ │ │Punc  │ │ │ │Punc  │ │           │      │
│   │  │ └──────┘ │ │ └──────┘ │ │ └──────┘ │           │      │
│   │  └──────────┘ └──────────┘ └──────────┘           │      │
│   └───────────────────────────────────────────────────┘      │
│                                                               │
└───────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────┼───────────────────────────────────┐
│                    处理层 (Processing Layer)                   │
│                          │                                   │
│   ┌──────────┐  ┌────────────┐  ┌───────────┐  ┌────────┐  │
│   │  Audio   │  │  Feature   │  │  Hotword  │  │ Logger │  │
│   │Processor │  │ Extractor  │  │  Manager  │  │  &     │  │
│   │          │  │  (Fbank)   │  │           │  │ Metrics│  │
│   └──────────┘  └────────────┘  └───────────┘  └────────┘  │
│                                                               │
│   ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│   │   VAD        │  │  Punctuation │  │ Speaker         │  │
│   │  (FSMN/      │  │  (CT-Punc)   │  │ Diarization     │  │
│   │   Silero)    │  │              │  │ (ECAPA+聚类)    │  │
│   └──────────────┘  └──────────────┘  └────────┬────────┘  │
│                                                  │           │
│   ┌──────────────────────────────────────────────▼────────┐  │
│   │              Text Aggregator (最终拼接)                │  │
│   │  分句 + 标点 + 说话人标签 → 结构化 Transcript          │  │
│   └──────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────┘
```

### 1.2 进程模型

```
                    ┌─ Main Goroutine (HTTP Serve)
                    │
  Main ──spawn─────►├─ Listener Goroutine (WebSocket Accept)
                    │
                    ├─ Health Check Goroutine
                    │
                    ├─ Metrics Collector Goroutine
                    │
                    └─ Worker Goroutines (按需)
                         │
                         ├─ Offline Request Handler ×N
                         │     └─ 借用引擎 → 推理 → 归还引擎
                         │
                         └─ WebSocket Session Handler ×M
                               └─ 仅在检测到语音段时临时借用引擎 → 推理 → 立即归还
```

### 1.3 数据流总览

#### 离线模式数据流

对外 HTTP 与 **《音频文件识别》** 一致：**上传 → `startAsr` → 轮询 `asrResult`（可选批量 `asrResults`）**；`audioId` / `taskId` 为**不透明字符串**（实现上可映射临时路径与内部 UUID，**禁止**在响应中暴露服务器绝对路径）。以下为服务端处理管线。

```
Client                          Server
  │                               │
  │── POST /asr/api/v1/file/upload ▶ ① 保存临时文件，返回 fileId（result）
  │── POST /asr/api/v1/file/startAsr ▶ ② 入队 OfflineTask（taskId）
  │◀── { message, result:taskId, status } ─│
  │── POST /asr/api/v1/file/asrResult ▶ ③ 轮询：排队/处理中/完成（result 为字符串状态码）
  │                               │  ④ 子任务：文件校验 & 解码（必要时 **FFmpeg**）
  │                               │  ⑤ 音频预处理（重采样/分帧）
  │                               │  ⑥ VAD 切分语音段
  │                               │  ⑦ 长段切片（<30s）
  │                               │  ⑧ 从 EnginePool 获取引擎
  │                               │  ⑨ 逐段 Paraformer 推理（**CTC 贪心**；上游可选 WFST/LM 见 §1.6、§4.2、§13.5）
  │                               │  ⑩ 标点恢复（对标 `AddPunc`；可与 ⑪ 并行策略见 §4.5）
  │                               │  ⑪ 说话人 embedding 提取 + 聚类（与 **vprEnable** 及 **vprName** 对应）
  │                               │  ⑫ Text Aggregator 合并分句（**本仓库无 ITN 步**）
  │◀── { message, result:"0", data:[...], status } ─│  ⑬ 归还引擎；data 元素见 §6.1.3（AsrText）
  │    sentence_id/begin_time/end_time/text/vprName…│
```

#### 实时模式数据流

对外 WebSocket `**ws(s)://<host>/asr/api/v1/stream**` 与 **《实时流音频识别》** 一致：**首帧文本 JSON**（`**type: 1100`** 认证与初始化）→ 成功应答 `**code: 2100**` → **二进制音频流** → **文本 JSON 结果**（`**code: 2300` / `2301`**）；**无**单独的「开流 / 结束」`headtype` 帧，结束以**断开连接**为准（建议断开前发送约 **5 s 全 0** 音频以收尾）。以下为服务端内部处理。

```
Client                          Server                    Engine
  │                               │                          │
  │── WS /asr/api/v1/stream ─────▶│                          │
  │── {"type":1100,...} ─────────▶│ 认证与初始化             │
  │◀── {"code":2100,"msg":""} ────│                          │
  │── Binary PCM/Opus (按块) ────▶│ ① 缓冲入队（≥40 ms/帧）  │
  │── ...                         │ ② 流式 VAD（FSMN ONNX）   │
  │                               │ ③ 有语音 → 借引擎推理 ───▶│
  │◀── JSON code:2300 每句 ───────│◀─ 识别/标点结果 ─────────│
  │                               │ ④ 归还引擎               │
  │── (可选) 全 0 音频 ~5 s ─────▶│ 刷尾                     │
  │── disconnect ────────────────▶│ 会话结束                 │
```

### 1.4 模型选型（ONNX）

本服务采用的 FunASR ONNX 模型与官方导出目录名一致（部署时路径可指向等价目录）。**加载与推理**统一经 Go 绑定 **onnxruntime_go** 调用本机 ONNX Runtime（详见 **§1.5**）。WFST / ITN 类资源本仓库不接入（§1.6）。

**ASR（语音转文字）**

- **离线**：非流式 Paraformer — `speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx`。
- **实时**：流式 Paraformer — `speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx`。

**VAD（语音活动检测）**

离线与实时两种模式在**语音段发现**阶段均使用同一 FSMN VAD 模型：`speech_fsmn_vad_zh-cn-16k-common-onnx`。

**分句与标点**

使用 `punc_ct-transformer_cn-en-common-vocab471067-large-onnx` 完成分句与标点。

**（上游）解码期 N-gram WFST/LM 与 ITN**

FunASR C++ 可在 `Forward` 内挂接 `speech_ngram_lm_zh-cn-ai-wesp-fst` 等 WFST，并在 `AddPunc` 之后对文本做 **ITN**（如 `fst_itn_zh`）。**本仓库进程内不加载、不调上述资源**；行为差异与对照见 **§1.6、§13.5**。


| 能力           | 模型名称                                                                     |
| ------------ | ------------------------------------------------------------------------ |
| 离线 ASR       | `speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx`        |
| 实时 ASR       | `speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx` |
| VAD（离线/实时共用） | `speech_fsmn_vad_zh-cn-16k-common-onnx`                                  |
| 分句 + 标点      | `punc_ct-transformer_cn-en-common-vocab471067-large-onnx`                |


上表中 **离线 ASR、实时 ASR、VAD、分句 + 标点** 四行所列目录（即下表四个名称）**均仅**通过 **onnxruntime_go** 运行，详见 **§1.5**。

### 1.5 ONNX 运行时（onnxruntime_go）

本方案中与 FunASR 对齐的下列 **四个导出目录**（均为 `.onnx` 资源）**一律**通过 **onnxruntime_go** 加载并推理；与 §1.4 选型表一一对应（不含上游 WFST / ITN）：


| 模型目录名                                                                    | 用途                                                                   |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| `speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx`        | 离线 ASR（非流式 Paraformer）                                               |
| `speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx` | 实时 ASR（流式 Paraformer，`**model.onnx` encoder + `decoder.onnx`**，§4.2） |
| `speech_fsmn_vad_zh-cn-16k-common-onnx`                                  | VAD（离线 / 实时共用）                                                       |
| `punc_ct-transformer_cn-en-common-vocab471067-large-onnx`                | 分句 + 标点（CT-Punc）                                                     |


说话人 embedding 等**其它** `.onnx`（如 ECAPA-TDNN）同样在进程内通过 **onnxruntime_go** 调用 Microsoft **ONNX Runtime** 执行（非纯 Go 自研推理器）。


| 项                | 约定                                                                                                                                                              |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Go 模块**        | **onnxruntime_go**，常见引用 `github.com/yalue/onnxruntime_go`（以 `go.mod` 锁定版本为准）。                                                                                   |
| **API 形态**       | 文中示例的 `ort.Session`、`ort.NewTensor`、`Session.Run`、`NewShape` 等即该绑定；**包名通常为 `ort`**。                                                                             |
| **原生依赖**         | 需与绑定版本匹配的 **ONNX Runtime 动态库**（如 Windows 下 `onnxruntime.dll`，Linux 下 `libonnxruntime.so`），随部署包或系统路径提供；**CPU / CUDA** 等于 `model.execution_provider` 选择对应 EP 构建物。 |
| **Session 生命周期** | 由 `EnginePool` / `ASREngine` 创建并池化（§4.1）；会话级**不**长期独占，与实时/离线调度策略一致。                                                                                             |
| **边界**           | `ASREngine` **仅**通过 onnxruntime_go 持有 **ONNX** `Session`（Paraformer / VAD / Punc / 说话人等）。**无** WFST 解码句柄、**无** ITN/Vellum 运行时。                                  |


### 1.6 本仓库与上游差异（WFST / ITN）


| 项              | 约定                                                                                                                    |
| -------------- | --------------------------------------------------------------------------------------------------------------------- |
| **本仓库**        | 离线/实时均在 **CTC 贪心**（或等价）ASR 之后接 **CT-Punc**；**不**配置、**不**调用 `model.ngram_lm.`*、`model.itn.*`（已从 `config.yml` 与代码路径移除）。 |
| **FunASR C++** | 可选在 `Forward` 内挂 **WFST/N-gram**（`LM_DIR`、`dec_handle`）；可选在 `AddPunc` 之后调 **ITN**（`ITN_DIR`）。顺序与资源语义见 **§4.2、§13.5**。 |
| **若需对齐官方全链路**  | 须在 Go 侧另行接入解码期 WFST/beam 与 ITN 后处理（或外部服务）；不在当前代码树交付范围内。                                                               |


---

## 2. 核心组件

### 2.1 组件清单


| 组件                     | 职责                                              | 所在层 |
| ---------------------- | ----------------------------------------------- | --- |
| `Server`               | HTTP & WebSocket 监听、路由注册                        | 接入层 |
| `OfflineHandler`       | 离线转写请求处理                                        | 接入层 |
| `WebSocketHandler`     | WebSocket 连接管理 & 协议解析                           | 接入层 |
| `StreamSessionManager` | 管理所有活跃的流式会话                                     | 会话层 |
| `StreamSession`        | 会话协调者（组合连接、状态机、识别执行器）                           | 会话层 |
| `WSConnection`         | 连接管理：收发消息、协议解析、心跳                               | 会话层 |
| `SessionStateMachine`  | 会话状态机：状态转换、UTT 边界判定                             | 会话层 |
| `RecognitionExecutor`  | 识别执行器：临时借引擎、推理、立即归还                             | 会话层 |
| `OfflineTask`          | 单个离线任务的执行                                       | 会话层 |
| `RequestDispatcher`    | 双队列调度（实时优先 + 离线）、限流、背压                          | 会话层 |
| `EnginePool`           | ONNX 推理引擎池（**onnxruntime_go**，§1.5；含健康检查、坏死剔除）  | 推理层 |
| `ASREngine`            | 单引擎实例（Paraformer/VAD/Punc 等 `ort.Session`，§1.5） | 推理层 |
| `AudioProcessor`       | 音频解码、重采样、声道转换、int16 PCM 解码；**非常见格式经 FFmpeg 转码** | 基础层 |
| `FeatureExtractor`     | Fbank 特征提取（优先 CGO Kaldi-native-fbank）           | 基础层 |
| `HotwordManager`       | 全局热词（文件）+ **接口注入**合并、运行时更新（§4.9）                | 基础层 |
| `SpeakerDiarizer`      | 说话人分离（ECAPA-TDNN embedding + 在线聚类）              | 基础层 |
| `TextAggregator`       | 分句 + 标点 + 说话人标签 → 结构化 Transcript                | 基础层 |
| `Metrics`              | 指标采集（延迟、吞吐、错误率）                                 | 基础层 |


---

## 3. 组件关系与协作

### 3.1 依赖关系图

```
Server
 ├── OfflineHandler
 │    ├── AudioProcessor
 │    ├── FeatureExtractor
 │    └── RequestDispatcher (离线队列, 低优先级) ──▶ EnginePool ──▶ ASREngine
 │                                              ├── Paraformer
 │                                              ├── VAD
 │                                              └── Punctuation
 │                                                  │
 │                                              HotwordManager
 │
 └── WebSocketHandler
      └── StreamSessionManager
           └── StreamSession ×N (协调者)
                ├── WSConnection (连接/协议/心跳)
                ├── SessionStateMachine (状态/UTT边界)
                ├── RecognitionExecutor (按UTT借引擎/推理/归还)
                │    └── EnginePool (实时队列, 高优先级) ──▶ ASREngine
                ├── RingBuffer (音频缓冲)
                └── StreamingVAD (FSMN VAD ONNX / onnxruntime_go，不占 EnginePool 槽位)

 RequestDispatcher
      ├── 实时优先队列 ──▶ EnginePool
      └── 离线队列     ──▶ EnginePool

 Metrics ◀── Server, OfflineHandler, WebSocketHandler, EnginePool, RequestDispatcher
 Logger  ◀── 所有组件
```

### 3.2 核心协作序列

#### 3.2.1 离线识别协作序列

```
OfflineHandler     AudioProcessor    RequestDispatcher    EnginePool    ASREngine
     │                    │                  │                 │             │
     │  Decode(file)      │                  │                 │             │
     │───────────────────▶│                  │                 │             │
     │◀── pcm []float32 ──│                  │                 │             │
     │                    │                  │                 │             │
     │  ExtractFbank(pcm) │                  │                 │             │
     │───────────────────▶│                  │                 │             │
     │◀── features [][]f32│                  │                 │             │
     │                    │                  │                 │             │
     │  Dispatch(task)    │                  │                 │             │
     │──────────────────────────────────────▶│                 │             │
     │                    │                  │  Get()          │             │
     │                    │                  │────────────────▶│             │
     │                    │                  │◀── engine ──────│             │
     │                    │                  │                 │             │
     │                    │                  │  Recognize()    │             │
     │                    │                  │──────────────────────────────▶│
     │                    │                  │◀── result ──────────────────│
     │                    │                  │                 │             │
     │                    │                  │  Put(engine)    │             │
     │                    │                  │────────────────▶│             │
     │                    │                  │                 │             │
     │  AddPunc（ASR 为 CTC 贪心；无上游 WFST/ITN） │             │
     │◀── result ─────────│                  │                 │             │
```

#### 3.2.2 实时识别协作序列

> **与 §6.2 的关系**：下图为**进程内**组件协作；**对客户端**的 WebSocket 顺序以 **§6.2**（`**type:1100`** → `**code:2100**` → **二进制音频** → 下行 `**code:2300`/`2301`**）为准。图中 `ready` / `partial` / `final` 表示会话层**内部消息类型**，经适配层映射后对外发送。

```
Client  WSHandler  SessMgr  StreamSession  SM  RingBuf  StreamVAD  RecogExec  EnginePool  ASREngine
  │        │         │           │          │     │        │          │           │           │
  │─connect▶│        │           │          │     │        │          │           │           │
  │        │─NewSess▶│           │          │     │        │          │           │           │
  │        │◀session─│           │          │     │        │          │           │           │
  │◀── ready ─│        │           │          │     │        │          │           │           │
  │        │        │           │          │     │        │          │           │           │
  │─pcm───▶│─onMsg─▶│           │          │     │        │          │           │           │
  │        │        │           │          │     │        │          │           │           │
  │        │        │           │─Write(buf)▶    │        │          │           │           │
  │        │        │           │          │     │─Feed()─▶│          │           │           │
  │        │        │           │          │◀─SPEECH───│          │           │           │
  │        │        │           │          │     │        │          │           │           │
  │        │        │           │          │     │◀─partial(定期推送)─│         │           │
  │        │        │           │          │     │        │          │           │           │
  │        │        │           │          │     │◀─END_UTT─│         │           │           │
  │        │        │           │          │     │        │─Recognize────Get()──────▶        │
  │        │        │           │          │     │        │          │◀──engine───│           │
  │        │        │           │          │     │        │────────Recognize──────────────▶│
  │        │        │           │          │     │        │◀────result─────────────────────│
  │        │        │           │          │     │        │─Put()────────▶        │           │
  │        │◀─final─│           │          │     │        │          │           │           │
  │◀final──│        │           │          │     │        │          │           │           │
  │        │        │           │          │     │        │─(异步)AddPunc────────Get()──────▶│
  │◀punc────│        │           │          │     │        │◀──punc───Put()────▶        │           │
```

`ready` / `partial` / `final`：会话层内部类型；**对客户端**下行 JSON 见 **§6.2**（`code` 为 `2300` / `2301` 等）。

---

## 4. 组件实现细节

### 4.0 实现参考：FunASR runtime/onnxruntime（C++）语音引擎

本设计中的 **语音引擎**（Paraformer 离线/在线、FSMN VAD、CT-Punc、流式特征与 CIF、热词等；**上游**另有 WFST 解码）在 **Go 中落地时，推荐直接借鉴** 上游 `**modelscope/FunASR`**（或 `**alibaba-damo-academy/FunASR**`）仓库目录 `**runtime/onnxruntime/**` 下的 **C++ 实现**：在 **不改变数学含义与调用顺序** 的前提下，将同类逻辑 **平移** 为 Go + **onnxruntime_go**，再叠加本服务的池化、会话、协议与观测（§4.1、§6）。

**可对照的主要源码路径（实现时按模块打开即可）**：


| 区域            | 路径（相对 `runtime/onnxruntime/`）                                    | 可借鉴内容                                                                                              |
| ------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 对外 API        | `include/funasrruntime.h`、`src/funasrruntime.cpp`                | 初始化、`FunOfflineInfer` / `FunASRInferBuffer`、资源生命周期、与 VAD/PUNC（及上游可选 ITN）的组合方式                      |
| 离线 Paraformer | `src/paraformer.cpp`                                             | 单 Session、`FbankKaldi`、`LfrCmvn`、`Forward`、`GreedySearch` / `BeamSearch`、热词 embedding              |
| 流式 Paraformer | `src/paraformer-online.cpp`、`src/paraformer-online.h`            | Online Fbank、LFR/CMVN、`CifSearch`、`ForwardChunk`、Encoder/Decoder 两阶段 `Run`、FSMN cache、`chunk_size` |
| VAD           | `src/fsmn-vad.cpp`、`src/fsmn-vad-online.cpp`、`src/e2e-vad.h` 等   | 整段/在线 FSMN VAD 推理与后处理                                                                              |
| 标点            | `src/punc-model.cpp`                                             | 文本 → CT-Transformer ONNX                                                                           |
| WFST / LM     | `src/wfst-decoder.cpp`、`src/wfst-decoder.h`                      | **上游**解码图、beam、与 `Forward` 衔接；本仓库 ASR 为贪心路径，差异见 §1.6、§13.5                                         |
| 示例与参数         | `bin/funasr-onnx-offline.cpp`、`bin/funasr-onnx-online-asr.cpp` 等 | `model_path` 键、CLI 默认 beam、热词文件格式                                                                  |


**边界（不必逐行照搬 C++）**：

- **ONNX 调用**：C++ 使用 `Ort::Session`；本服务统一经 **onnxruntime_go**（§1.5），张量构造与名称枚举按绑定写法即可。
- **FST 栈**：**仅上游 C++** 全链路使用；本仓库 **不** 集成 OpenFst / WFST / ITN 运行时（§1.6）。
- **接入层**：对外 HTTP 以 **《音频文件识别》**、WebSocket 以 **《实时流音频识别》** 为准（§6）；语音算法仍可对齐全文 **§4.0** C++ 与 **§13.5**，**不必复制** FunASR 自带 WebSocket 示例的网络代码。

**与 §4.2、§13.5 的关系**：§4.2 给出 **API/张量/状态** 的落地映射表；§13.5 给出 **流水线语义** 对照；**§4.0** 明确 **实现阶段应以 C++ 源码为「可抄作业」的参考**，减少重复踩坑。

### 4.1 EnginePool — 推理引擎池

池中每个 `ASREngine` 通过 **onnxruntime_go**（§1.5）持有若干 `ort.Session`（Paraformer / VAD / Punc 等）；**无** WFST 解码器会话。

#### 设计目标

- ONNX Runtime Session 创建成本高（加载模型需数秒），必须池化复用
- 引擎实例非线程安全，同一时刻只能被一个任务使用
- 支持动态扩缩容（可选）
- **实时会话不长期持有引擎**：仅在需要推理时临时借用，推理完立即归还
- **坏死引擎自动剔除**：推理中出现致命错误的引擎标记为 dead，移出池并尝试重建
- 所有推理调用通过 `recover()` 捕获 panic，防止单引擎崩溃拖垮整个服务

#### 数据结构

```go
package engine

type ASREngine struct {
    id          string
    paraformer  *ParaformerModel  // Paraformer 推理封装
    vad         *VADModel         // VAD 推理封装
    punc        *PuncModel        // 标点恢复封装（可选，可为 nil）
    hotwords    *HotwordManager
    mu          sync.Mutex        // 保护实例级别的并发调用
    dead        bool              // 标记为坏死，将被池剔除
    inUse       bool
    errCount    int               // 连续错误计数，用于熔断判断
    createdAt   time.Time
    lastUsedAt  time.Time
    warm        bool
}

type ParaformerModel struct {
    session    *ort.Session
    inputName  string            // 模型输入节点名
    outputName string            // 模型输出节点名
    blankID    int               // CTC blank token ID
    vocab      []string          // 词表，用于 token→text 转换
    meta       ModelMeta         // 模型元信息（特征维度等）
    cmvn       *CMVN             // 全局 CMVN 参数（FunASR Paraformer 必需）
}

type CMVN struct {
    mean   []float32  // 各维度的均值
    variance []float32 // 各维度的方差
}

type VADModel struct {
    session    *ort.Session
    threshold  float64           // 语音激活阈值
    minSpeech  int               // 最短语音帧数
    minSilence int               // 最短静音帧数（用于断句）
}

type PuncModel struct {
    session    *ort.Session
    vocab      []string          // 标点标签表
}

// 引擎池
type EnginePool struct {
    pool       chan *ASREngine   // 带缓冲 channel 作为池
    maxSize    int
    createFn   func() (*ASREngine, error)  // 工厂函数
    cfg        ModelConfig       // 保存配置用于重建引擎
    mu         sync.RWMutex
    metrics    *EngineMetrics
    maxConsecErrors int           // 连续错误阈值，超过则标记 dead（默认 3）
}

type EngineMetrics struct {
    totalCreated    atomic.Int64
    totalDestroyed  atomic.Int64
    totalDead       atomic.Int64  // 坏死引擎计数
    totalRebuilt    atomic.Int64  // 重建引擎计数
    waitCount       atomic.Int64
    waitDuration    atomic.Int64  // 纳秒累计
    idleCount       func() int    // 当前空闲数
    inUseCount      func() int    // 当前使用中
}

// EngineHealth 引擎健康状态
type EngineHealth int
const (
    EngineHealthy  EngineHealth = iota
    EngineDegraded              // 有过错误但可恢复
    EngineDead                  // 连续错误超阈值，需剔除
)
```

#### 核心方法

```go
// NewEnginePool 创建引擎池
func NewEnginePool(size int, cfg ModelConfig, hotwords *HotwordManager) (*EnginePool, error)

// Get 从池中获取引擎，阻塞直到可用或超时
func (p *EnginePool) Get(ctx context.Context) (*ASREngine, error)

// Put 归还引擎到池中
func (p *EnginePool) Put(e *ASREngine)

// Warmup 预热所有引擎（启动时调用）
func (p *EnginePool) Warmup(ctx context.Context) error

// Close 关闭池，释放所有资源
func (p *EnginePool) Close() error

// PutWithCheck 归还引擎，附带健康检查
// 如果引擎被标记为 dead，不归还到池中，而是尝试异步重建
func (p *EnginePool) PutWithCheck(e *ASREngine, err error)

// RebuildEngine 异步重建一个新引擎替代 dead 引擎
func (p *EnginePool) RebuildEngine(ctx context.Context)

// MarkDead 标记引擎为坏死
func (e *ASREngine) MarkDead(reason string)
```

#### 初始化流程

```go
func NewEnginePool(size int, cfg ModelConfig, hotwords *HotwordManager) (*EnginePool, error) {
    pool := &EnginePool{
        pool:    make(chan *ASREngine, size),
        maxSize: size,
    }

    // 并行初始化所有引擎
    eg, ctx := errgroup.WithContext(context.Background())
    for i := 0; i < size; i++ {
        i := i
        eg.Go(func() error {
            engine, err := newEngine(ctx, cfg, hotwords, i)
            if err != nil {
                return fmt.Errorf("engine %d: %w", i, err)
            }
            pool.pool <- engine
            return nil
        })
    }
    if err := eg.Wait(); err != nil {
        return nil, err
    }
    return pool, nil
}
```

---

### 4.2 ASREngine — 单引擎实例

以下推理代码中的 `ort.*` API 均来自 **onnxruntime_go**（§1.5）。**语音引擎的模块划分、初始化参数与推理入口**以 FunASR `**runtime/onnxruntime`** C++为参照（`include/funasrruntime.h`、`bin/funasr-onnx-offline.cpp` 等），**实现时可按 §4.0 对照 C++ 源码平移**；下表用于 **逐项对齐、确保可落地**；与全链路语义对照见 **§13.5**。

#### 与 FunASR `runtime/onnxruntime`（C++）实现映射


| C++ 侧（`funasrruntime.h` / 示例 CLI）                                             | 含义                                                                                          | 本设计落地（Go）                                                                                                                                         |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `FunOfflineInit(model_path, thread_num, use_gpu, batch_size)`                 | 构造 **OfflineStream**：按 `model_path` 可选加载 ASR / VAD / PUNC（及上游可选 ITN）；`batch_size` 供 GPU 批推理 | `newEngine` / `EnginePool` 工厂：加载 ASR/VAD/Punc/说话人等 ONNX；**不**加载 ITN/`LM_DIR`（§1.6）                                                                |
| `model_path` 键 `MODEL_DIR`                                                    | Paraformer 目录：`model.onnx`（或 `model_quant.onnx`）、`config.yaml`、`am.mvn`、`tokens.txt`        | `model.paraformer.onnx` / `tokens` / `cmvn`；**与上游目录结构一致**便于替换模型                                                                                   |
| `QUANTIZE` / `BLADEDISC`                                                      | 是否量化权重、BladeDisc 路径                                                                         | 配置项或按文件名推断 `model.onnx` vs `model_quant.onnx`；不支持 BladeDisc 时跳过                                                                                   |
| `VAD_DIR`、`VAD_QUANT`                                                         | FSMN VAD：`model.onnx`、`vad.yaml`、`vad.mvn`                                                  | `model.vad.onnx`（及配套 yaml/mvn 若单独存放）                                                                                                              |
| `PUNC_DIR`、`PUNC_QUANT`                                                       | CT-Transformer：`model.onnx`、`punc.yaml`                                                     | `model.punc.onnx` / `vocab`                                                                                                                       |
| `LM_DIR`                                                                      | N-gram WFST：`TLG.fst`、`config.yaml`、`lexicon.txt`                                           | **本仓库未实现**；ASR 为 CTC 贪心，见 §1.6                                                                                                                    |
| `ITN_DIR`                                                                     | `zh_itn_tagger.fst`、`zh_itn_verbalizer.fst`                                                 | **本仓库未实现**（§1.6）                                                                                                                                  |
| `FunASRWfstDecoderInit(handle, ASR_OFFLINE, glob_beam, lat_beam, am_scale)`   | LM 解码器；**仅当配置了 `LM_DIR`** 时与 C++ 示例一致传入 beam                                                | **本仓库无对应接口**；与 C++ 有 `LM_DIR` 时行为不对等（§13.5）                                                                                                       |
| `FunOfflineReset(handle, dec_handle)` / `WfstDecoder::StartUtterance`         | 新 utterance 前重置流与解码状态                                                                       | `ASREngine.Reset()` / 每 VAD 段调用解码器 `StartUtterance`（与 `funasrruntime.cpp` 中循环一致）                                                                  |
| `CompileHotwordEmbedding` + `FunWfstDecoderLoadHwsRes(inc_bias, hws_map)`     | NN 热词向量 + WFST 热词图增量                                                                        | `HotwordManager`：解析「词 权重」→ `hws_map`；**embedding 路径**与 **FST 热词** 两条均需接时对齐 C++                                                                    |
| `FunOfflineInfer` / `FunOfflineInferBuffer`                                   | 音频 →（VAD 切段）→ `Forward(..., hw_emb, dec_handle)` → `AddPunc` → （上游可选）`ITN`                  | `OfflinePipeline`：**ASR → 标点**；**无** ITN 步（§1.3、§1.6）                                                                                             |
| `FunASRInit` + `FunASROnlineInit(asr, chunk_size)`，`chunk_size` 默认 `{5,10,5}` | 流式 Paraformer 块（**帧**语义，见下节）                                                                | `model.paraformer_online.*`（**encoder + decoder 双 ONNX**）+ `stream.chunk_size`（**字节**，WS）；**帧级 chunk** 与 **CIF/overlap** 见 **§4.2 流式 Paraformer** |
| `FsmnVadInit` / `FsmnVadOnlineInit`                                           | VAD 与在线 VAD 包装                                                                              | 离线 `DetectVAD`；实时 **§4.6** `StreamingVAD`（独立 Session，可与 EnginePool 分离）                                                                            |
| `CTTransformerInit` / `CTTransformerInfer`                                    | 标点仅文本                                                                                       | `ASREngine.AddPunctuation`（纯文本输入）                                                                                                                 |
| `thread_num`                                                                  | `FunOfflineInit` 等传入                                                                        | 映射到 **§7** `intra_op_threads` / `inter_op_threads`（与 ONNX Runtime `SessionOptions` 一致）                                                            |


**推理模式**：

- **无 `LM_DIR`**：C++ 侧常为 **CTC 贪心**（或等价），下列示例 `ctcGreedyDecode` 可对齐。**本仓库始终对应此路径。**
- **有 `LM_DIR`**：C++ 在 `Forward` 内走 **WFST/beam**，与 **本仓库贪心 ASR** 不对等；若需与官方 **TLG** 解码对齐须另行开发（§13.5）。

**音频与缓冲**：

- `FunASRInferBuffer` / `FunOfflineInferBuffer` 的 `wav_format`（`pcm` / `PCM`）与非 wav/pcm 的 **FFmpeg** 路径，与 **§4.3** `AudioProcessor` 一致。

#### 流式 Paraformer（`paraformer-online`：chunk、张量、状态）

**参考源码**：`runtime/onnxruntime/src/paraformer-online.cpp`、`paraformer-online.h`；在线 CLI 说明见 `bin/funasr-onnx-online-asr.cpp`（`MODEL_DIR` 目录内需 `**model.onnx` + `decoder.onnx` + `config.yaml` + `am.mvn`**）。

**1. 三层「chunk」不要混用**


| 名称                                | 含义                                                                                | 典型值 / 来源                                                                                                                |
| --------------------------------- | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `stream.chunk_size`               | WebSocket **服务端内部** PCM 缓冲块大小                                                     | 如 **1920** B ≈ 60 ms @ 16 kHz mono int16；客户端最小发送 **1280** B（40 ms），见 §6.2.4 / §7                                        |
| `FunASRInferBuffer` 步长            | C++ 示例里对整段音频 **切窗送入在线句柄** 的字节步长（`funasr-onnx-online-asr.cpp` 中 `step = 9600*2` 等） | 实现可自定；**须**保证 `input_finished` 最后一块为 true                                                                               |
| `**chunk_size` 三元组 `{c0,c1,c2}`** | **声学特征帧**粒度，用于 **CIF（`CifSearch`）** 与 **帧特征 overlap（`AddOverlapChunk`）**          | `ParaformerOnline` 默认 `**{5,10,5}`**（`paraformer-online.h`）；`FunASROnlineInit(asr_handle, chunk_size)` 可覆盖，**须与导出模型配套** |


**2. 双 ONNX 与配置**

- 流式与离线不同：C++ `**Paraformer::InitAsr(en_model, de_model, ...)`** 加载 **两个** Session：**encoder** = 目录内 `model.onnx`（或 `model_quant.onnx`），**decoder** = `**decoder.onnx`**（见在线 CLI 帮助文案）。
- 前端参数 `**lfr_m` / `lfr_n`、`frame_length` / `frame_shift`、`n_mels**` 来自同目录 `**config.yaml**`（`LoadOnlineConfigFromYaml`），并得到 `**feat_dims = lfr_m * n_mels**`（在线特征维，进入 encoder 的最后一维）。

**3. Encoder `Run`（`ForwardChunk`）**

- **输入（按 C++ 绑定顺序，共 2 个）**  
  - **[0]** 特征张量，形状 `**[1, T, feat_dims]`**，`feat_dims = lfr_m * n_mels`；数据为当前块经 **Online Fbank → Online LFR + CMVN → `sqrt_factor` 缩放 → `GetPosEmb` 加位置偏置** 后的帧序列。  
  - **[1]** 长度，形状 `**[1]`**，标量值为 **帧数 `T`**（`num_frames`）。
- **输出（至少 3 个，按 C++ 使用顺序）**  
  - **[0]** encoder 隐层，用于 CIF；  
  - **[1]** 长度相关输出；  
  - **[2]** **CIF 的 `alphas`**（与 `CifSearch` 对齐）。
- **张量名字符串**：FunASR 在 `Paraformer::InitAsr`（online）里用 `**GetInputName(encoder_session, 0/1)`**、`**GetOutputName(encoder_session, 0/1/2)**` 按**索引**绑定，**不同导出版本的实际字符串可能不同**。Go 侧应 `**Session` 启动时枚举 `GetInputCount` / `GetOutputCount` 与名称**，或读模型 metadata，**不要硬编码别名**（除非锁定某一版 ONNX）。

**4. CIF 与 `chunk_size`**

- `CifSearch` 使用 `chunk_size[0]`、`chunk_size[1]`、`chunk_size[2]` 对 **首尾 alpha** 做掩码，并与 `**hidden_cache_` / `alphas_cache_`** 拼接跨块状态；尾块用 `**tail_alphas**`（来自 `config.yaml` 的 `predictor_conf.tail_threshold`）与 `is_last_chunk` 收尾。
- `**is_last_chunk**`、`**AddOverlapChunk**`：在 `Forward` 末尾根据当前帧数与 `chunk_size` 关系拆分 **first/last chunk** 或单次 `ForwardChunk`（与 C++ `input_finished` 分支一致）。

**5. Decoder `Run`**

- 输入由 `**CifSearch` 得到的 `list_frame**` 拼成 `**acoustic_embeds**`（形状 `**[1, L, encoder_size]**`）及长度；并与 encoder 输出 **[0][1]**、以及 **每层 FSMN cache** 一并送入 decoder。  
- C++ 中 decoder 输入个数为 `**4 + fsmn_layers`**（`paraformer.cpp`），FSMN cache 初始形状 `**[1, fsmn_dims, fsmn_lorder]**`（`InitCache` 全零），每步 `Run` 后用输出侧 **更新 cache** 供下一块使用。  
- 输出 **[0]** 经 `**GreedySearch`**（`decoder_shape[2]` 为词表维度）得到当前块文本；流式 `**final_res` 多块拼接** 与 `FunASRInferBuffer` 行为一致。

**6. 状态缓存（须按句/会话重置）**


| 成员（C++）                                 | 作用                                                                    |
| --------------------------------------- | --------------------------------------------------------------------- |
| `input_cache_`                          | 波形未凑满一帧 shift 的尾部样本                                                   |
| `reserve_waveforms_`                    | LFR 截断后保留的波形，供下轮与 `OnlineLfrCmvn` 对齐                                  |
| `lfr_splice_cache_`                     | LFR 拼接剩余帧                                                             |
| `start_idx_cache_`                      | `GetPosEmb` 全局时间索引                                                    |
| `alphas_cache_` / `hidden_cache_`       | **CIF 跨块**残留                                                          |
| `feats_cache_`                          | **帧特征 overlap**（`chunk_size[0]+chunk_size[2]` 行），`AddOverlapChunk` 使用 |
| `fsmn_init_cache_` / decoder 侧 cache 向量 | **Decoder FSMN** 跨步状态                                                 |


- `**Reset()`**：调用 `**InitCache()**`，并重置 `**is_first_chunk` / `is_last_chunk**` 等标志；**新 utterance（如新 VAD 段）必须** 与 C++ `FunASRReset` / 新会话一致执行，否则流式结果漂移。

**7. Go 侧落地建议**

- 实现 `**ParaformerOnlineState`**（或挂在 `ASREngine` 的 `online *OnlineASR`），**完整移植** `ExtractFeats` → `ForwardChunk` → `CifSearch` 数据流；**禁止**用离线单 Session `Recognize` 冒充流式。  
- `**RecognitionExecutor`** 在实时路径借引擎时，对 **同一会话** 复用 **同一套 Online 状态**；归还池时可只释放 **独占锁**，状态随 `StreamSession` 走或按池策略克隆（与 C++「每 `FunASROnlineInit` 句柄」一致即可）。  
- 配置 **§7**：`paraformer_online` 应显式 `**encoder_onnx`（`model.onnx`）** 与 `**decoder_onnx`**，并 `**config.yaml` / `am.mvn` / `tokens**`；另增可选 `**frame_chunk: [5, 10, 5]**`（与 `FunASROnlineInit` 对齐），**勿与 `stream.chunk_size` 混淆**。

#### Paraformer 推理

```go
const (
    minFeatureFrames = 3  // 最小输入帧数
    featureDim       = 80 // fbank 维度
)

// Recognize 执行语音识别（带 panic 恢复和输入校验）
//   - features: fbank 特征 [T, D]，D=80
//   - 返回识别文本和 token 置信度
//   - 本仓库为 CTC 贪心，与 C++ 无 FunASRWfstDecoderInit / 无 TLG 时对齐；若接入 LM 须在 Recognize 内或并列 API 接 WFST/beam（§4.2；当前未实现 §1.6）
func (e *ASREngine) Recognize(ctx context.Context, features [][]float32) (*RecognizeResult, error) {
    // 前置校验
    if len(features) == 0 {
        return nil, ErrInvalidInput
    }
    if len(features) < minFeatureFrames {
        return nil, fmt.Errorf("%w: at least %d frames required, got %d", ErrInvalidInput, minFeatureFrames, len(features))
    }
    if len(features[0]) != featureDim {
        return nil, fmt.Errorf("%w: feature dim mismatch, expected %d, got %d", ErrInvalidInput, featureDim, len(features[0]))
    }

    e.mu.Lock()
    defer e.mu.Unlock()

    // panic 恢复：防止单引擎崩溃拖垮整个服务
    defer func() {
        if r := recover(); r != nil {
            e.MarkDead(fmt.Sprintf("panic during recognize: %v", r))
        }
    }()

    // 1. 应用 CMVN（FunASR Paraformer 必需，不是可选的）
    if e.paraformer.cmvn != nil {
        features = applyCMVN(features, e.paraformer.cmvn)
    }

    // 2. 构造 ONNX 输入 tensor [1, T, D]
    inputShape := ort.NewShape(1, int64(len(features)), int64(len(features[0])))
    flatData := flattenFeatures(features) // [1 * T * D]
    inputTensor, err := ort.NewTensor(ort.NewFloatingPointData[float32](flatData), inputShape)
    if err != nil {
        return nil, fmt.Errorf("%w: create tensor: %v", ErrInferenceFailed, err)
    }

    // 3. 运行推理
    output, err := e.paraformer.session.Run(
        ort.NewRuntimeValue(e.paraformer.inputName, inputTensor),
    )
    if err != nil {
        return nil, fmt.Errorf("%w: onnx run: %v", ErrInferenceFailed, err)
    }

    // 4. CTC Greedy 解码
    //    logits shape: [1, T', vocab_size]
    logits := output[0].GetData().([]float32)
    vocabSize := len(e.paraformer.vocab)
    tokens := ctcGreedyDecode(logits, vocabSize, e.paraformer.blankID)
    //    tokens → text: 通过 vocab 词表转换
    text := tokensToText(tokens, e.paraformer.vocab)

    // 5. 热词替换
    text = e.hotwords.Apply(text)
    return &RecognizeResult{Text: text, Tokens: tokens}, nil
}

// ctcGreedyDecode CTC 贪心解码
// 1. argmax: 每个时间步取概率最大的 token
// 2. 去重: 连续相同的 token 只保留一个
// 3. 去除 blank: 移除 blank token
func ctcGreedyDecode(logits []float32, vocabSize int, blankID int) []int {
    T := len(logits) / vocabSize
    var result []int
    prevToken := -1
    for t := 0; t < T; t++ {
        offset := t * vocabSize
        maxIdx := 0
        maxVal := logits[offset]
        for v := 1; v < vocabSize; v++ {
            if logits[offset+v] > maxVal {
                maxVal = logits[offset+v]
                maxIdx = v
            }
        }
        if maxIdx == blankID {
            continue // 跳过 blank
        }
        if maxIdx != prevToken {
            result = append(result, maxIdx)
        }
        prevToken = maxIdx
    }
    return result
}

// applyCMVN 对特征做全局均值方差归一化
func applyCMVN(features [][]float32, cmvn *CMVN) [][]float32 {
    for t := range features {
        for d := range features[t] {
            features[t][d] = (features[t][d] - cmvn.mean[d]) / (cmvn.variance[d] + 1e-10)
        }
    }
    return features
}
```

#### VAD 推理

```go
// DetectVAD 对整段音频做 VAD 检测，返回语音段列表
func (e *ASREngine) DetectVAD(ctx context.Context, pcm []float32) ([]SpeechSegment, error) {
    // 1. 分帧送入 VAD 模型
    // 2. 获取每帧概率
    // 3. 阈值判定 + 平滑
    // 4. 输出 [start_ms, end_ms] 段列表
    return segments, nil
}
```

#### 标点恢复

```go
// AddPunctuation 给文本添加标点
func (e *ASREngine) AddPunctuation(ctx context.Context, text string) (string, error) {
    if e.punc == nil {
        return text, nil
    }
    // 1. 文本 tokenize
    // 2. 送入标点模型
    // 3. 在每个字后插入预测的标点
    return punctuatedText, nil
}
```

#### 离线后处理（本仓库）

标点后直接分句与结构化输出（时间戳、说话人等）。**无** `NgramLMRescorer` / `ITNProcessor` 等 Go 类型；上游 FunASR 若在解码期或标点后使用 WFST/ITN，参见 **§1.6、§13.5**。

---

### 4.3 AudioProcessor — 音频处理

```go
package audio

type AudioProcessor struct {
    targetSampleRate int        // 16000
    targetChannels   int        // 1 (单声道)
    maxDuration      time.Duration
    maxFileSize      int64
}

type AudioInfo struct {
    SampleRate int
    Channels   int
    BitsPerSample int
    Duration   time.Duration
    Format     string  // "wav", "pcm", "mp3"
}

// Decode 从文件/字节解码为 PCM float32
func (p *AudioProcessor) Decode(data []byte, format string) ([]float32, *AudioInfo, error)

// Resample 重采样到目标采样率
// 使用线性插值或 sinc 插值
func (p *AudioProcessor) Resample(pcm []float32, fromRate, toRate int) []float32

// ToMono 多声道转单声道（取平均）
func (p *AudioProcessor) ToMono(pcm []float32, channels int) []float32

// Normalize 归一化到 [-1, 1]
func (p *AudioProcessor) Normalize(pcm []float32, bitsPerSample int) []float32

// Validate 校验音频参数是否合法
func (p *AudioProcessor) Validate(info *AudioInfo) error
```

#### WAV 解码实现要点

```go
func (p *AudioProcessor) DecodeWAV(data []byte) ([]float32, *AudioInfo, error) {
    // 1. 解析 RIFF header
    // 2. 检查 fmt chunk: PCM/Float, 采样率, 声道数, 位深
    // 3. 定位 data chunk
    // 4. 根据 bit depth 转换:
    //    - int16 → float32: sample / 32768.0
    //    - int24 → float32
    //    - float32 → 直接使用
    //    - float64 → float32
    // 5. 多声道交织 → 分离 → 取平均 → 单声道
    // 6. 重采样到 16000Hz
    return pcm, info, nil
}
```

#### PCM 格式约定（默认输入）

- 采样率：16000 Hz
- 位深：16 bit (signed, little-endian)
- 声道：1 (单声道)
- 字节序：Little-endian

#### FFmpeg 格式转换（离线优先）

对 **MP3、AAC、M4A、OGG、FLAC、Opus** 等压缩或封装格式，以及 **WAV 内非 PCM 编码**（如 ADPCM）等场景，**统一调用本机 `ffmpeg` 可执行文件** 将输入转为管线所需的标准 PCM，再进入后续 `Resample` / `Validate`（若 ffmpeg 已直接输出 16 kHz 单声道 s16le，可跳过重复重采样）。

对 **常见视频容器**（如 MP4/MOV/MKV/WebM/AVI/FLV/WMV/MPEG 广播流等），同样经 FFmpeg **解复用并仅抽取音轨**（实现上在 `-i` 之后使用 **`-vn`** 禁用视频输出，避免对画面编码），再输出 **s16le、单声道、16000 Hz**。与 **MP4/M4A** 等需读索引的容器一样，**离线解码优先使用磁盘路径 `ffmpeg -i <path>`**，避免对整段媒体通过 stdin 喂入导致无法 seek、时长异常等问题（见 `AudioProcessor.Decode` / `DecodeFile` 注释）。

**策略**


| 路径            | 说明                                                                                                                                       |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| **原生解码**      | **WAV（PCM/常见整型与 float）**、**裸 PCM** 仍由进程内 Go 代码解析，避免子进程开销与依赖。                                                                             |
| **FFmpeg 转码** | 不在上述范围或原生解码失败时，将上传字节写入 **stdin** 或临时文件，由 ffmpeg 输出 **raw s16le、单声道、16000 Hz** 到 **stdout**（或临时文件），再转为 `[]float32` 进入 `FeatureExtractor`。视频/需索引的容器在离线任务中 **以临时文件路径 `-i`** 解码；仅音轨的内存路径仍可用 stdin，但不宜用于 moov 在尾部的 MP4 等。 |
| **禁用**        | `audio.ffmpeg.enabled: false` 时仅允许原生支持的格式，否则返回 **40001**（格式不支持）。                                                                         |


**调用约定（设计层）**

- **可执行文件路径**：`audio.ffmpeg.binary`（默认 `"ffmpeg"`，依赖 `PATH`；可填绝对路径）。
- **参数**：禁止通过 shell 拼接用户上传的文件名；使用 `exec.CommandContext(ctx, binary, args...)`，`stdin` 管道喂入原始字节或 `-i` 指向受控临时路径；设置 **超时**（`audio.ffmpeg.timeout`，建议与 `server.write_timeout` 同量级或略小）。
- **资源**：并发离线任务多时，转码与推理争抢 CPU；可与 `RequestDispatcher` 离线队列长度联动限流。
- **失败**：`ffmpeg` 未安装、非零退出、超时、输出为空 → **40004**（音频损坏/无法解码）或 **503**（转码服务不可用），日志中记录 stderr 摘要（勿记录完整用户文件内容）。

**典型输出目标（实现参考）**

```
-i <path> -vn -f s16le -acodec pcm_s16le -ac 1 -ar 16000 -
```

（`-vn` 仅输出音频；具体 `-i` 与管道形式以实现为准，需与 `ffmpeg` 版本兼容。）

---

### 4.4 FeatureExtractor — Fbank 特征提取

> **性能策略**：优先使用 CGO 调用 Kaldi-native-fbank（SIMD 优化，性能远超纯 Go），Go 原生实现作为 fallback。配合 `sync.Pool` 复用特征矩阵，减少 GC 压力。

```go
package feature

// FeatureProvider 特征提取接口，支持多种后端
type FeatureProvider interface {
    Extract(pcm []float32) ([][]float32, error)
    ExtractStreaming(chunk []float32) ([][]float32, error)
    Reset()
}

// KaldiNativeFbankProvider CGO 实现，调用 Kaldi-native-fbank（推荐）
// 优势：经过 SIMD 优化，与 FunASR Python 使用的 Kaldi fbank 完全对齐
type KaldiNativeFbankProvider struct {
    opts  *C.FbankOptions    // CGO Fbank 配置
    pool  *sync.Pool         // 特征矩阵复用池
}

// GoNativeFbankProvider 纯 Go 实现作为 fallback
// 适用于不支持 CGO 的交叉编译环境
type GoNativeFbankProvider struct {
    cfg  FbankConfig
    pool *sync.Pool
}

type FbankConfig struct {
    SampleRate     int     // 16000
    NumMels        int     // 80 (与 Paraformer 一致)
    FrameLengthMs  int     // 25
    FrameShiftMs   int     // 10
    FFTSize        int     // 512
    FMin           float64 // 0
    FMax           float64 // 8000
    PreemphCoeff   float64 // 0.97
    WindowType     string  // "hamming"
    MelNormType    string  // "slaney"
}

type FeatureExtractor struct {
    cfg         FbankConfig
    melFilterbank [][]float32  // 预计算的 Mel 滤波器组 [nMels, fftSize/2+1]
    hammingWindow []float32    // 预计算的 Hamming 窗
    fft          *FFT          // FFT 实例
}

// Extract 从 PCM float32 提取 fbank 特征
// 输入: pcm []float32 (单声道, 已重采样)
// 输出: features [][]float32, shape [T, nMels]
func (e *FeatureExtractor) Extract(pcm []float32) ([][]float32, error)

// ExtractStreaming 增量提取（用于实时模式）
// 每次传入新的 chunk，返回新增的帧
func (e *FeatureExtractor) ExtractStreaming(chunk []float32) ([][]float32, error)
```

#### 提取流程（与 FunASR Python 对齐）

```
PCM float32 [N]
    │
    ▼ 预加重: y[n] = x[n] - 0.97 * x[n-1]
    │
    ▼ 分帧: frameLen = 25ms * 16000 = 400 samples
    │        hopLen  = 10ms * 16000 = 160 samples
    │        frameCount = (N - frameLen) / hopLen + 1
    │
    ▼ 加窗: hamming window
    │
    ▼ 零填充至 FFTSize (512)
    │
    ▼ FFT → 功率谱 P[k] = |X[k]|² / FFTSize
    │
    ▼ Mel 滤波器组: 80 个三角滤波器，范围 0-8000Hz
    │        M = filterbank @ P
    │
    ▼ log: features = log(M + 1e-10)
    │
    ▼ CMVN (必需): 均值方差归一化
    │   加载 am.mvn 文件，对每帧特征做全局归一化
    │   feat[d] = (feat[d] - mean[d]) / sqrt(var[d] + 1e-10)
    │
    ▼ 输出: [T, 80] float32
```

---

### 4.5 StreamSession — 流式会话协调者

> **设计原则**：StreamSession 不持有 ASREngine，仅在需要推理时通过 RecognitionExecutor 临时借用引擎。

#### 组件拆分

```
StreamSession (协调者)
    ├── WSConnection         — 连接管理：收发消息、协议解析、心跳
    ├── SessionStateMachine  — 会话状态机：状态转换、UTT 边界判定
    ├── RecognitionExecutor  — 识别执行器：临时借引擎/推理/立即归还
    ├── RingBuffer           — 环形音频缓冲区
    └── StreamingVAD         — 流式 FSMN VAD（speech_fsmn_vad…，onnxruntime_go；不借 EnginePool）
```

```go
package stream

// StreamSession 会话协调者，组合三个子组件
type StreamSession struct {
    id            string
    conn          *WSConnection           // 连接管理
    sm            *SessionStateMachine    // 状态机
    executor      *RecognitionExecutor    // 识别执行器（不持有引擎）
    buffer        *RingBuffer             // 环形音频缓冲区
    streamVAD     *StreamingVAD           // FSMN VAD（onnxruntime_go，§1.5；不占 ASREngine 池）
    featureBuf    *FeatureBuffer          // 流式特征提取
    cancel        context.CancelFunc
    createdAt     time.Time
    lastActiveAt  time.Time
    stats         SessionStats
    mu            sync.Mutex
}

type SessionConfig struct {
    SampleRate      int           `json:"sample_rate"`
    Format          string        `json:"format"`
    EnablePunc      bool          `json:"enable_punc"`
    PuncAsync       bool          `json:"punc_async"`       // 标点异步补齐，默认 true
    SilenceTimeout  time.Duration `json:"silence_timeout"`
    MaxBuffer       time.Duration `json:"max_buffer"`
    PartialInterval time.Duration `json:"partial_interval"`  // partial 推送间隔，默认 300ms
    Hotwords        []string      `json:"hotwords"`
}

type SessionStats struct {
    TotalAudioMs         int64
    TotalUTTs            int32
    AvgUTTDurationMs     float64
    RecognitionTimeMs    int64
    EngineBorrowTimeMs   int64  // 引擎借用总时长
    EngineBorrowCount    int32  // 引擎借用次数
}
```

#### 会话生命周期

> **Wire 协议**：对外以 **§6.2**（`**type:1100`** 认证 → `**code:2100**` → **二进制音频**；下行 `**code:2300`/`2301`**）为准。下列 `ReadMessage` / `ServerMsg` 表示**已解码后的内部抽象**；`WSConnection` 或协议适配层负责 **WebSocket 帧 ↔ 本节分支** 的转换（例如认证成功后收到的二进制帧标为 `audio`）。

> **适配层（与 §6 一致）**：下文 `ServerMsg{Type: "ready"|"partial"|"final"|…}` **不得**原样作为对客户端的 JSON。写出前须映射为 **§6.2** 文本帧，例如：认证成功 → `{"code":2100,"msg":""}`；识别成功片段 → `**code:2300`**，填入 `**name**`（= 1100 的 `micName`）、`**sentence_id`、`begin_time`/`end_time`（ms）、`text`、`timespan**`；`**status_code**`：`partial` 推中间结果 → `**1**`，句末 `final` → `**0**`（与 §6.2.5 一致）。致命错误 → `**code:2301**` + `msg`。内部 `Type: "error"` / 数值 `Code` 仅供会话层，须经同一适配层翻译。

```go
func (s *StreamSession) Run(ctx context.Context) {
    // 1. 内部就绪（对外映射为 {"code":2100,"msg":""}，见 §6.2.3）
    s.conn.Send(ServerMsg{Type: "ready", SessionID: s.id, SeqID: s.sm.NextSeq()})

    // 2. 消息循环（msg.Type 为内部枚举，非客户端原始 JSON 的 type 字段）
    for {
        msg, err := s.conn.ReadMessage(ctx)
        if err != nil {
            break // 连接关闭或错误
        }
        switch msg.Type {
        case "audio":    // 二进制 PCM 帧
            s.onAudioChunk(msg.Data)
        case "config":
            s.onConfig(msg.Payload)
        case "ping":
            s.conn.Send(ServerMsg{Type: "pong", SeqID: s.sm.NextSeq()})
        case "end":
            s.onEnd()
            return
        case "reset":
            s.onReset()
        case "hotwords":
            s.onUpdateHotwords(msg.Payload)
        }
    }

    // 3. 清理（无需归还引擎，因为没有持有）
    s.cleanup()
}

func (s *StreamSession) onAudioChunk(data []byte) {
    // 1. 解码 PCM chunk: int16 little-endian → float32
    pcm := decodePCMInt16ToFloat32(data) // 关键：按 int16 解码，不是直接转 float32
    if len(pcm) == 0 {
        s.conn.Send(ServerMsg{Type: "error", Code: 40002, Message: "invalid PCM data"})
        return
    }

    // 2. 写入环形缓冲区
    s.buffer.Write(pcm)

    // 3. 送入 StreamingVAD（内嵌 FSMN VAD ONNX，不经 EnginePool）
    event := s.streamVAD.Feed(pcm)

    switch event.Type {
    case VADSpeechStart:
        s.sm.OnSpeechStart()

    case VADSpeechContinue:
        // 定期推送 partial（临时借引擎做识别，立即归还）
        if s.sm.ShouldPushPartial() {
            s.pushPartial()
        }

    case VADEndOfUTT:
        // 句末 → 临时借引擎做最终识别，立即归还
        s.finalizeCurrentUTT()
    }
}

func (s *StreamSession) pushPartial() {
    // 1. 取当前缓冲区中的语音段
    uttPCM := s.buffer.ReadFrom(s.sm.CurrentUTTStartSample())

    // 2. 临时借引擎 → 推理 → 立即归还
    result, err := s.executor.RecognizeOnce(s.executor.Ctx(), uttPCM, false) // false = 不要标点
    if err != nil {
        // 非致命错误：跳过本次 partial，不中断会话
        return
    }

    // 3. 推送 partial
    s.conn.Send(ServerMsg{
        Type:     "partial",
        Text:     result.Text,
        SeqID:    s.sm.NextSeq(),
        UTTID:    s.sm.CurrentUTTID(),
        AudioMs:  s.buffer.DurationSince(s.sm.CurrentUTTStartSample()),
    })
}

func (s *StreamSession) finalizeCurrentUTT() {
    // 1. 取当前语音段
    uttPCM := s.buffer.ReadFrom(s.sm.CurrentUTTStartSample())

    // 2. 临时借引擎 → 推理 → 立即归还
    result, err := s.executor.RecognizeOnce(s.executor.Ctx(), uttPCM, s.executor.Config().EnablePunc)
    if err != nil {
        if isFatalError(err) {
            // 致命错误：通知客户端
            s.conn.Send(ServerMsg{Type: "error", Code: 52001, Message: "inference failed"})
        }
        return
    }

    // 3. 发送 final
    uttID := s.sm.CurrentUTTID()
    s.conn.Send(ServerMsg{
        Type:        "final",
        Text:        result.Text,
        SeqID:       s.sm.NextSeq(),
        UTTID:       uttID,
        DurationMs:  s.buffer.DurationSince(s.sm.CurrentUTTStartSample()),
        Confidence:  result.Confidence,
    })

    // 4. 如果需要标点且配置了异步模式
    if s.executor.Config().EnablePunc && s.executor.Config().PuncAsync {
        // 异步补齐标点，不阻塞主流程
        go func() {
            puncText, err := s.executor.AddPunctuationOnce(s.executor.Ctx(), result.Text)
            if err == nil && puncText != result.Text {
                s.conn.Send(ServerMsg{
                    Type:  "punc_corrected",
                    Text:  puncText,
                    UTTID: uttID,
                    SeqID: s.sm.NextSeq(),
                })
            }
        }()
    }

    // 5. 推进状态和缓冲区
    s.sm.OnUTTEnd()
    s.buffer.AdvanceTo(s.sm.CurrentUTTStartSample())
}

// cleanup 清理会话资源（不涉及引擎归还）
func (s *StreamSession) cleanup() {
    s.cancel()
    s.buffer.Reset()
    s.streamVAD.Reset()
    s.conn.Send(ServerMsg{Type: "ended", Stats: s.stats})
    s.conn.Close()
}
```

#### 4.5.1 RecognitionExecutor — 识别执行器

```go
type RecognitionExecutor struct {
    pool   *EnginePool
    hotwords *HotwordManager
    config SessionConfig
    ctx    context.Context
}

// RecognizeOnce 临时借引擎做一次推理，推理完立即归还
// 无论成功失败，引擎一定会归还到池中
func (ex *RecognitionExecutor) RecognizeOnce(ctx context.Context, pcm []float32, needPunc bool) (*RecognizeResult, error) {
    // 1. 提取特征
    features, err := ex.extractFeatures(pcm)
    if err != nil {
        return nil, fmt.Errorf("%w: %v", ErrInvalidInput, err)
    }

    // 2. 从池中借用引擎
    engine, err := ex.pool.Get(ctx)
    if err != nil {
        return nil, fmt.Errorf("%w: %v", ErrEnginePoolExhausted, err)
    }
    defer ex.pool.PutWithCheck(engine, err) // 确保归还

    // 3. 推理
    result, inferErr := engine.Recognize(ctx, features)
    if inferErr != nil {
        return nil, inferErr
    }

    // 4. 标点（同步模式，由调用方决定是否需要）
    if needPunc {
        result.Text, _ = engine.AddPunctuation(ctx, result.Text)
    }

    return result, nil
}

// AddPunctuationOnce 单独借引擎做标点恢复（用于异步补齐）
func (ex *RecognitionExecutor) AddPunctuationOnce(ctx context.Context, text string) (string, error) {
    engine, err := ex.pool.Get(ctx)
    if err != nil {
        return text, err
    }
    defer ex.pool.PutWithCheck(engine, err)
    return engine.AddPunctuation(ctx, text)
}
```

#### 4.5.2 WSConnection — 连接管理

```go
type WSConnection struct {
    conn          *websocket.Conn
    writeMu       sync.Mutex     // 写锁，防止并发写
    lastPingAt    time.Time
    pingInterval  time.Duration  // 心跳间隔，默认 30s
    pongTimeout   time.Duration  // pong 超时，默认 10s
}

// ReadMessage 读取一条消息（区分二进制音频和文本控制命令）
func (c *WSConnection) ReadMessage(ctx context.Context) (*ClientMsg, error)

// Send 发送服务端消息（带写锁保护）
func (c *WSConnection) Send(msg ServerMsg) error

// StartHeartbeat 启动心跳检测 goroutine
// 定期发 ping，如果 pong 超时则触发断连
func (c *WSConnection) StartHeartbeat(ctx context.Context)

// Close 关闭连接
func (c *WSConnection) Close() error
```

#### 4.5.3 SessionStateMachine — 会话状态机

```go
type SessionStateMachine struct {
    mu               sync.Mutex
    state            SessionState
    currentUTTID     int32
    currentUTTStart  int64   // 绝对样本序号
    lastPartialTime  time.Time
    partialInterval  time.Duration
    seqCounter       uint64  // 消息序号生成器
}

func (sm *SessionStateMachine) NextSeq() uint64
func (sm *SessionStateMachine) OnSpeechStart()
func (sm *SessionStateMachine) OnUTTEnd()
func (sm *SessionStateMachine) ShouldPushPartial() bool
func (sm *SessionStateMachine) CurrentUTTID() int32
func (sm *SessionStateMachine) CurrentUTTStartSample() int64
func (sm *SessionStateMachine) OnReset()
```

#### 4.5.4 PCM int16 解码函数

```go
// decodePCMInt16ToFloat32 将 int16 little-endian PCM 解码为 float32 [-1, 1]
// WebSocket 二进制帧格式固定为 int16 PCM LE, 16kHz, 单声道
func decodePCMInt16ToFloat32(data []byte) []float32 {
    if len(data)%2 != 0 {
        return nil // 数据长度必须是 2 的倍数
    }
    samples := make([]float32, len(data)/2)
    for i := 0; i < len(samples); i++ {
        // Little-endian: 低字节在前
        low := uint16(data[i*2])
        high := uint16(data[i*2+1])
        sample := int16(low | (high << 8))
        samples[i] = float32(sample) / 32768.0
    }
    return samples
}
```

---

### 4.6 StreamingVAD — 流式语音活动检测

> **与 FunASR C++ 对齐**：离线整段见 `FsmnVadInit` + `FsmnVadInfer`；流式包装见 `FsmnVadOnlineInit`（在已初始化的 VAD 句柄上派生在线状态）。本设计 `StreamingVAD` 等价于「在线 VAD + 帧级状态机」，输入为 **PCM 流**，输出为 **端点事件**（与 C++ 侧先得到 VAD 段再送 ASR 的分工一致）。
>
> **与 §1.5 / §4.2 对齐**：流式路径上的语音概率由 **FSMN VAD**（`speech_fsmn_vad_zh-cn-16k-common-onnx`）经 **onnxruntime_go** 推理得到，与离线 `ASREngine.DetectVAD` **同一模型、同一绑定**。`StreamingVAD` **不**从 `EnginePool` 借用 **整台 ASREngine**（避免与 Paraformer 争用）；其内部持有 **仅含 VAD 的 `*VADModel`（`*ort.Session`）**，可在每个 `StreamSession` 内创建，或进程内 **只读共享单例**（实现二选一，须保证并发 `Run` 安全策略与 onnxruntime_go 约定一致）。
>
> **双门限**：`computeVADProb`（ONNX 概率）+ `computeEnergy`（能量下限，抑制极低信噪比误触发），再结合 `vad.`* 中的 `threshold`、最短语音/静音帧做状态机。

```go
package stream

// VADModel 定义见 §4.2 package engine；此处为跨包引用示意

type VadEventType int
const (
    VADSilence        VadEventType = iota
    VADSpeechStart
    VADSpeechContinue
    VADEndOfUTT        // 检测到一句话结束
)

type VadEvent struct {
    Type      VadEventType
    Timestamp time.Time
    Duration  time.Duration
}

// StreamingVAD 流式端点检测：FSMN VAD ONNX（onnxruntime_go）+ 能量辅助 + 状态机
type StreamingVAD struct {
    cfg       VadConfig
    vadModel  *VADModel        // §4.2；权重即 model.vad.onnx（§1.5），与 EnginePool 内 ASREngine 中 VAD 同源可选共享

    // 内部统一用帧数计量，time.Duration 仅用于配置输入（帧长与特征提取对齐，默认 25ms / 10ms hop @16kHz）
    frameSize    int              // 每帧样本数 (如 400 = 25ms @16kHz)
    hopSize      int              // 帧移 (如 160 = 10ms @16kHz)
    minSpeechFrames int           // 最短语音帧数，由 MinSpeech Duration 换算
    minSilenceFrames int          // 最短静音帧数（断句阈值），由 MinSilence Duration 换算
    maxSpeechFrames  int          // 最长语音帧数（强制断句），由 MaxSpeech Duration 换算

    // 帧缓冲：使用固定大小 slice + 头尾指针，避免 append 导致底层数组膨胀
    frameBuf     []float32        // 固定大小: frameSize * 2
    frameBufLen  int              // 当前缓冲区有效数据长度
    speechFrames int              // 当前连续语音帧计数
    silenceFrames int             // 当前连续静音帧计数
    totalSpeechFrames int         // 当前 UTT 累计语音帧（用于强制断句）
    state        VadState
}

type VadConfig struct {
    Threshold   float64       `json:"threshold"`    // 语音激活阈值，默认 0.5（与 ONNX 概率比较）
    MinEnergy   float64       `json:"min_energy"`   // 能量下限，默认极小正值，用于辅助门限
    MinSpeech   time.Duration `json:"min_speech"`   // 最短语音时长，默认 250ms
    MinSilence  time.Duration `json:"min_silence"`  // 断句静音阈值，默认 500ms
    MaxSpeech   time.Duration `json:"max_speech"`   // 超长强制断句，默认 30s
    SampleRate  int           `json:"sample_rate"`  // 采样率，用于换算帧数，默认 16000
}

type VadState int
const (
    VadSilence VadState = iota
    VadSpeech
)

// NewStreamingVAD 创建流式 VAD；vadModel 由同一套 model.vad 路径初始化（onnxruntime_go，§1.5）
func NewStreamingVAD(cfg VadConfig, vadModel *VADModel) *StreamingVAD {
    sr := cfg.SampleRate
    if sr == 0 {
        sr = 16000
    }
    frameSize := int(float64(sr) * 25 / 1000)   // 25ms 帧，与 fbank 帧长对齐
    hopSize := int(float64(sr) * 10 / 1000)     // 10ms hop
    hopMs := float64(hopSize) / float64(sr) * 1000.0
    return &StreamingVAD{
        cfg:              cfg,
        vadModel:         vadModel,
        frameSize:        frameSize,
        hopSize:          hopSize,
        minSpeechFrames:  int(float64(cfg.MinSpeech.Milliseconds()) / hopMs),
        minSilenceFrames: int(float64(cfg.MinSilence.Milliseconds()) / hopMs),
        maxSpeechFrames:  int(float64(cfg.MaxSpeech.Milliseconds()) / hopMs),
        frameBuf:         make([]float32, frameSize*2),
    }
}

// Feed 输入一段音频 chunk，返回 VAD 事件
// 使用固定缓冲区，不产生额外内存分配
func (v *StreamingVAD) Feed(chunk []float32) VadEvent {
    // 将 chunk 追加到帧缓冲
    n := copy(v.frameBuf[v.frameBufLen:], chunk)
    v.frameBufLen += n
    if v.frameBufLen > len(v.frameBuf) {
        copy(v.frameBuf, v.frameBuf[v.hopSize:])
        v.frameBufLen -= v.hopSize
    }

    if v.frameBufLen < v.frameSize {
        return VadEvent{Type: VADSilence}
    }

    frame := v.frameBuf[:v.frameSize]

    energy := computeEnergy(frame)
    prob := v.computeVADProb(frame) // FSMN VAD，onnxruntime_go（§1.5）

    isSpeech := prob > v.cfg.Threshold && energy > v.cfg.MinEnergy

    if isSpeech {
        v.speechFrames++
        v.silenceFrames = 0
        v.totalSpeechFrames++
    } else {
        v.silenceFrames++
        v.speechFrames = 0 // 静音段打断连续语音计数
    }

    remaining := v.frameBufLen - v.hopSize
    copy(v.frameBuf, v.frameBuf[v.hopSize:])
    v.frameBufLen = remaining

    switch v.state {
    case VadSilence:
        if v.speechFrames >= v.minSpeechFrames {
            v.state = VadSpeech
            return VadEvent{Type: VADSpeechStart}
        }
    case VadSpeech:
        if v.totalSpeechFrames >= v.maxSpeechFrames {
            v.resetUTT()
            return VadEvent{Type: VADEndOfUTT}
        }
        if v.silenceFrames >= v.minSilenceFrames {
            v.state = VadSilence
            v.resetUTT()
            return VadEvent{Type: VADEndOfUTT}
        }
        return VadEvent{Type: VADSpeechContinue}
    }
    return VadEvent{Type: VADSilence}
}

func (v *StreamingVAD) resetUTT() {
    v.speechFrames = 0
    v.silenceFrames = 0
    v.totalSpeechFrames = 0
}

func (v *StreamingVAD) Reset() {
    v.resetUTT()
    v.frameBufLen = 0
    v.state = VadSilence
}

// computeVADProb 当前帧语音概率：speech_fsmn_vad_zh-cn-16k-common-onnx，经 onnxruntime_go Session.Run
// 输入需与离线 VAD 一致：通常先将 frame 转为 fbank（维数、帧移与 §4.4 / model.feature 对齐），再送入模型
func (v *StreamingVAD) computeVADProb(frame []float32) float64 {
    if v.vadModel == nil {
        return 0 // 生产环境应注入 VADModel；仅测试可改为能量启发式
    }
    // feats := vadFbank(frame)              // 与 ASREngine.DetectVAD 相同特征管线
    // out := v.vadModel.session.Run(...)    // onnxruntime_go
    // return sigmoidOrFrameProb(out)
    return 0
}

// computeEnergy 计算帧能量（辅助门限）
func computeEnergy(frame []float32) float64 {
    var sum float64
    for _, s := range frame {
        sum += float64(s * s)
    }
    return sum / float64(len(frame))
}
```

---

### 4.7 RingBuffer — 环形音频缓冲区

> **设计说明**：使用绝对递增序号 (writeSeq/readSeq)，环内索引通过 `% size` 映射。读写边界用 sequence number 表示，支持回绕后的正确区间读取。

```go
type RingBuffer struct {
    data     []float32    // 固定大小环形数组
    size     int          // 环形数组容量（样本数）
    writeSeq int64        // 绝对写入序号（递增，不回绕）
    readSeq  int64        // 绝对读取序号（递增，不回绕）
    mu       sync.Mutex
}

// NewRingBuffer 创建环形缓冲区
// maxDuration: 最大缓冲时长, sampleRate: 采样率
func NewRingBuffer(maxDuration time.Duration, sampleRate int) *RingBuffer {
    size := int(maxDuration.Seconds()) * sampleRate
    return &RingBuffer{
        data: make([]float32, size),
        size: size,
    }
}

// Write 写入样本，writeSeq 递增
func (r *RingBuffer) Write(samples []float32) int {
    r.mu.Lock()
    defer r.mu.Unlock()
    n := min(len(samples), r.size)
    for i := 0; i < n; i++ {
        r.data[int(r.writeSeq+int64(i))%r.size] = samples[i]
    }
    r.writeSeq += int64(n)
    return n
}

// ReadFrom 读取从 startSample 到当前写入位置的所有样本
// startSample 是绝对序号，如果已被覆盖则返回空
func (r *RingBuffer) ReadFrom(startSample int64) []float32 {
    r.mu.Lock()
    defer r.mu.Unlock()
    if startSample < r.readSeq || startSample >= r.writeSeq {
        return nil
    }
    length := int(r.writeSeq - startSample)
    result := make([]float32, length)
    for i := 0; i < length; i++ {
        result[i] = r.data[int(startSample+int64(i))%r.size]
    }
    return result
}

// AdvanceTo 推进读取位置到 toSeq
func (r *RingBuffer) AdvanceTo(toSeq int64) {
    r.mu.Lock()
    defer r.mu.Unlock()
    if toSeq > r.readSeq {
        r.readSeq = toSeq
    }
}

// WriteSeq 返回当前写入序号
func (r *RingBuffer) WriteSeq() int64 { return r.writeSeq }

// ReadSeq 返回当前读取序号
func (r *RingBuffer) ReadSeq() int64 { return r.readSeq }

// DurationSince 计算从 startSample 到当前写入位置的时长(ms)
func (r *RingBuffer) DurationSince(startSample int64, sampleRate int) int64 {
    r.mu.Lock()
    defer r.mu.Unlock()
    return int64(float64(r.writeSeq-startSample) / float64(sampleRate) * 1000)
}

// Len 返回当前缓冲区有效数据量
func (r *RingBuffer) Len() int {
    r.mu.Lock()
    defer r.mu.Unlock()
    return int(r.writeSeq - r.readSeq)
}

// Reset 重置缓冲区
func (r *RingBuffer) Reset() {
    r.mu.Lock()
    defer r.mu.Unlock()
    r.writeSeq = 0
    r.readSeq = 0
}
```

---

### 4.8 RequestDispatcher — 双队列调度器

> **设计原则**：实时请求和离线请求隔离到不同队列，实时队列有绝对优先权。

```go
type Priority int
const (
    PriorityOffline Priority = iota  // 低优先级
    PriorityRealtime                 // 高优先级
)

type RequestDispatcher struct {
    realtimeQueue  chan *DispatchTask  // 实时优先队列
    offlineQueue   chan *DispatchTask  // 离线队列
    realtimeMax    int                 // 实时队列最大并发
    realtimeActive atomic.Int32       // 当前实时并发数
    offlineMax     int                 // 离线队列最大并发
    offlineActive  atomic.Int32       // 当前离线并发数
    maxQueueSize   int                 // 队列最大等待数
    timeout        time.Duration
    metrics        *DispatchMetrics
}

type DispatchTask struct {
    ID       string
    Priority Priority
    Fn       func(ctx context.Context, pool *EnginePool) (interface{}, error)
    ResultCh chan *DispatchResult
}

type DispatchResult struct {
    Data interface{}
    Err  error
}

// Dispatch 提交任务到对应优先级队列
// 队列满时返回 ErrQueueFull (429)
func (d *RequestDispatcher) Dispatch(ctx context.Context, task *DispatchTask) (*DispatchResult, error) {
    // 检查并发限制
    switch task.Priority {
    case PriorityRealtime:
        if d.realtimeActive.Load() >= int32(d.realtimeMax) {
            return nil, ErrQueueFull
        }
        select {
        case d.realtimeQueue <- task:
        case <-ctx.Done():
            return nil, ctx.Err()
        default:
            return nil, ErrQueueFull
        }
    case PriorityOffline:
        if d.offlineActive.Load() >= int32(d.offlineMax) {
            return nil, ErrQueueFull
        }
        select {
        case d.offlineQueue <- task:
        case <-ctx.Done():
            return nil, ctx.Err()
        default:
            return nil, ErrQueueFull
        }
    }

    // 等待结果
    select {
    case result := <-task.ResultCh:
        return result, nil
    case <-ctx.Done():
        return nil, ctx.Err()
    }
}

// worker 处理实时队列（高优先级 worker goroutine）
func (d *RequestDispatcher) realtimeWorker(ctx context.Context, pool *EnginePool) {
    for task := range d.realtimeQueue {
        d.realtimeActive.Add(1)
        result, err := task.Fn(ctx, pool)
        task.ResultCh <- &DispatchResult{Data: result, Err: err}
        d.realtimeActive.Add(-1)
    }
}

// worker 处理离线队列（低优先级 worker goroutine）
func (d *RequestDispatcher) offlineWorker(ctx context.Context, pool *EnginePool) {
    for task := range d.offlineQueue {
        d.offlineActive.Add(1)
        result, err := task.Fn(ctx, pool)
        task.ResultCh <- &DispatchResult{Data: result, Err: err}
        d.offlineActive.Add(-1)
    }
}
```

#### 背压策略


| 场景           | 策略                          |
| ------------ | --------------------------- |
| 实时队列满        | 返回 429 给客户端，建议降低发送频率        |
| 离线队列满        | 返回 429，建议稍后重试               |
| 实时流写入过快      | 发送 `backpressure` 消息提示客户端降速 |
| partial 结果积压 | 丢弃旧 partial，只保留最新           |
| 引擎池耗尽        | 实时优先，离线排队等待超时返回 50002       |


---

### 4.9 HotwordManager — 热词管理

#### 热词来源与接口约定

**结论：热词不仅来自配置文件，也必须支持从接口加载**，与全局热词 **合并** 后参与解码（非「仅文件」二选一）。


| 来源                     | 适用场景                                                                                                     | 说明                                              |
| ---------------------- | -------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| **文件** `hotwords.file` | 全进程基线                                                                                                    | 启动加载 + `reload_interval` 热重载；适合行业默认词表           |
| **离线 HTTP**            | `POST /asr/api/v1/file/startAsr` 请求体可选 `hotwords`（§6.1.2，Go 扩展）                                          | **任务级**：逗号分隔字符串，解析后与全局 **合并**，仅本任务有效            |
| **实时 WebSocket**       | `GET /asr/api/v1/stream`：首帧 `**type:1100`** 中带 `**hotwordId**`（§6.2）；可选 **Go 扩展** `hotwords` 逗号串（§6.2.8） | **会话级**；与 **《实时流音频识别》** 对齐时以 `**hotwordId`** 为准 |


**合并规则（推荐默认）**

1. 将 **全局（文件）** 与 **接口注入** 做 **并集**；同一词语 **以接口侧 `score` 为准**（若接口未给分，用全局或默认分）。
2. 离线：合并结果仅在 `OfflineHandler` 该次任务内使用，**不回写**全局 `HotwordManager` 常驻表（避免请求间串扰）。
3. 实时：每个 `StreamSession` 维护 **本会话有效热词视图**（初始 = 全局 ∪ `**hotwordId`** 解析结果 ∪ §6.2.8 可选 `**hotwords**`）；**不**影响其他 WebSocket 连接。
4. `hotwords.enabled: false` 时：**忽略**接口与文件以外的扩展（或整体关闭热词，以实现为准）。

**安全与限额**

- 对单次请求 / 单会话的接口热词 **条数、总字符长度** 设上限（如 `hotwords.max_extra_words`、`max_request_chars`），超限返回 **400** 或截断并打日志。
- 网关层可对 `hotwords` 字段单独限流；日志中 **不** 完整打印用户热词（脱敏或哈希）。

```go
type HotwordManager struct {
    words    []Hotword
    trie     *TrieNode      // 前缀树，用于快速匹配
    mu       sync.RWMutex
}

type Hotword struct {
    Word     string
    Score    float32        // 热词加权分数
}

func (h *HotwordManager) Load(file string) error
func (h *HotwordManager) Update(words []Hotword)       // 更新全局基线（文件重载或管理 API）
func (h *HotwordManager) MergeGlobalWith(extra []Hotword) []Hotword // 全局 ∪ 接口，去重保留分数大者
func (h *HotwordManager) Apply(text string) string     // 热词替换（对合并后表）
func (h *HotwordManager) GetScore(word string) float32
```

---

## 5. 数据格式标准

### 5.1 音频输入格式


| 格式           | 说明                                | 限制                                              |
| ------------ | --------------------------------- | ----------------------------------------------- |
| **PCM (推荐)** | 原始 PCM 数据，int16/float32，16kHz，单声道 | 无压缩，适合实时流                                       |
| **WAV**      | PCM 封装，支持 8/16/24/32 bit          | 离线：进程内解析；非 PCM 编码见下                             |
| **MP3**      | MPEG-1 Audio Layer III            | 离线：**经 FFmpeg 转 PCM**（§4.3）                     |
| **视频容器**   | MP4/MOV/MKV/WebM/AVI/FLV/WMV/MPEG/TS 等 | 离线：**经 FFmpeg 抽音轨** 转 PCM（§4.3）；无音轨或扩展名未识别则失败 |
| **其他**       | AAC/M4A/OGG/FLAC/Opus 等           | 离线：经 **FFmpeg** 统一转码；未部署 ffmpeg 且未启用则 **40001** |


**FFmpeg 与实时模式**：`**audioType: pcm`** 时二进制帧为 **int16 PCM 16 kHz 单声道**；`**audioType: opus`** 时为 Opus 帧（§6.2.4）。不在服务端对实时流调用 ffmpeg。客户端若需从麦克风/文件推送**其它**编码，应在**客户端**先转码或走离线接口。

#### PCM 字节布局（int16）

```
字节序: Little-endian
┌──────┬──────┐
│ Byte0│ Byte1│  → sample[0] = Byte0 + Byte1<<8  (int16, [-32768, 32767])
├──────┼──────┤
│ Byte2│ Byte3│  → sample[1]
├──────┼──────┤
│ ...  │ ...  │
└──────┴──────┘
采样率: 16000 Hz
每帧: 640 bytes = 320 samples = 20ms（特征/VAD 帧长常用）
WebSocket 入站：客户端单次至少 **1280 bytes**（40 ms @ 16 kHz mono int16）；服务端内部可再按 **1920 bytes/块**（约 60 ms）缓冲（§6.2.4、§7）
```

### 5.2 Fbank 特征格式

```
Shape: [T, 80]
Type:  float32
Range: 大约 [-15, 15] (log mel)
归一化: **CMVN（必需）** — FunASR Paraformer 官方模型训练时使用了全局 CMVN，
        推理时必须加载 am.mvn 文件并应用，否则准确率会大幅下降。
        CMVN 公式: feat[d] = (feat[d] - mean[d]) / sqrt(var[d] + 1e-10)

存储格式 (内存中):
features[t][d] = 第 t 帧、第 d 个 mel band 的 log 能量值
T = (audio_samples - frame_length) / hop_length + 1
```

### 5.3 ONNX 模型输入输出

本节描述各 `.onnx` 张量约定；在进程内由 **onnxruntime_go** 执行（§1.5）。

#### Paraformer

```
输入:
  名称:  "waveform" 或 "feats" (取决于导出配置)
  Shape: [1, T, 80]
  Type:  float32
  含义: fbank 特征序列

输出:
  名称:  "encoder_out" / "decoder_out"
  Shape: [1, T', vocab_size]  (概率矩阵)
  含义: 每个时间步的 token 概率

解码: Greedy CTC 解码
  text = argmax(logits, dim=-1) → 去重连续重复 → 去除 blank
```

#### FSMN-VAD

```
输入:
  名称:  "input"
  Shape: [1, T, dim]  (dim 通常为 400+)
  含义: 原始音频帧特征

输出:
  名称:  "output"
  Shape: [1, T, 1]
  含义: 每帧语音概率 [0.0, 1.0]
```

#### CT-Punc (标点恢复)

```
输入:
  名称:  "input_ids"
  Shape: [1, L]  (int64, token 序列)
  含义: 识别出的文本 token 序列

输出:
  名称:  "logits"
  Shape: [1, L, num_punc_classes]
  含义: 每个字后插入的标点类别概率
```

### 5.4 内部数据结构

```go
// 识别结果
type ASRResult struct {
    Text      string           `json:"text"`
    Segments  []Segment        `json:"segments,omitempty"`
    Duration  float64          `json:"duration"`
    Confidence float64         `json:"confidence,omitempty"`
}

type Segment struct {
    Start     float64          `json:"start"`
    End       float64          `json:"end"`
    Text      string           `json:"text"`
    Confidence float64         `json:"confidence,omitempty"`
}

// OfflineUtteranceItem 与《音频文件识别》`asrResult` / `asrResults` 成功时 data[] 元素（AsrText）一致（§6.1.3）
type OfflineUtteranceItem struct {
    SentenceID int    `json:"sentence_id"`           // 已返回句/字计数语义与上游文档一致
    StatusCode int    `json:"status_code"`           // 单句完成通常为 0
    BeginTime  int    `json:"begin_time"`            // ms，相对整段识别起点
    EndTime    int    `json:"end_time"`              // ms
    Text       string `json:"text"`
    Timespan   int64  `json:"timespan,omitempty"`    // 服务端时间戳，可算延时
    VprName    string `json:"vprName,omitempty"`     // 如「说话人1」；未开 VPR 可省略或空
}

// VAD 语音段
type SpeechSegment struct {
    StartMs  int    `json:"start_ms"`
    EndMs    int    `json:"end_ms"`
    Duration int    `json:"duration_ms"`
}

// 引擎推理结果（内部）
type RecognizeResult struct {
    Tokens    []int
    TokenProb []float32
    Text      string
    Confidence float64
}
```

---

## 6. 接口标准

下文路径以 `**/asr/api/v1**` 为前缀；**监听端口**以配置 `server.port` 为准。

### 6.1 离线转写（上传 → 排队 → 轮询）

离线整段转录采用 **三步 HTTP**（**不**使用单次 multipart 直传直出）；由 `**taskId`** 关联异步任务。可选第四步 `**asrResults**` 批量轮询。平台侧可对上传音频做转码、切分、静音检测等以加速识别（与《音频文件识别》描述一致）。

#### 6.1.0 统一 JSON 信封（`message` / `result` / `status`）

**上传、建任务、轮询** 三类接口的响应体均包含：


| 字段        | 类型     | 说明                                                                                                           |
| --------- | ------ | ------------------------------------------------------------------------------------------------------------ |
| `message` | string | 错误信息；成功时通常为空字符串 `""`                                                                                         |
| `result`  | string | **业务主载荷**：上传时为 **文件 id**；`startAsr` 时为 **任务 id**；`asrResult` / `asrResults` 时为 **状态码字符串**（见 §6.1.3 / §6.1.4） |
| `status`  | string | 与 HTTP 状态码**同义**的字符串形式，如 `**"200"`** 表示本响应体成功返回（业务层仍可能通过 `result` 表达失败）                                      |


- **约定**：客户端应解析 `**result` 字符串**（如 `"0"`、`"1"`、`"-1"`），**不要**与数字类型混用；实现返回 JSON 时保持类型一致（见 §6.1.3 示例）。
- **安全**：`result` 中的 **文件 id / 任务 id** 为**不透明**标识；**禁止**向客户端返回服务器临时文件的**绝对路径**。
- **可选认证** `author`：请求体中可包含 `**author`**（object）；**可不填**。

`**author` 对象（可选）**


| 字段             | 类型     | 说明     |
| -------------- | ------ | ------ |
| `app_id`       | string | 应用标识   |
| `hardwareinfo` | string | 硬件信息   |
| `license_id`   | string | 许可证 id |
| `pri_key`      | string | 私钥     |
| `pub_key`      | string | 公钥     |


失败时：`message` 非空，`status` 可为非 `"200"` 或 **HTTP 层** 4xx/5xx（与网关策略一致）；**轮询**场景下 `**result` 为 `"-1"`** 表示任务或查询出错（见 §6.1.3）。

#### 6.1.1 `POST /asr/api/v1/file/upload`

将 **音频或视频** 文件上传到识别服务：服务端按 **原始文件名扩展名** 推断格式（实现上与 `AudioProcessor` / FFmpeg demuxer 对齐，例如 `.mp4`/`.mov` → `mov`，`.mkv` → `matroska`，`.ts` → `mpegts`）；**不在此列举的扩展名** 可能被拒绝。视频仅转写 **音轨**（第一条可用音频流），画面不参与识别。

- **Content-Type**：`multipart/form-data`
- **请求参数**


| 名称     | 类型   | 说明   |
| ------ | ---- | ---- |
| `file` | file | 音频或视频文件（须带受支持的扩展名） |


- **成功响应**（JSON）

```json
{
  "message": "",
  "result": "123daascgdfadfsscdeassscx",
  "status": "200"
}
```

- `**result**`：**文件 id**，后续 `**startAsr` 的 `audioId`** 填该值。

#### 6.1.2 `POST /asr/api/v1/file/startAsr`

- **Content-Type**：`application/json`
- **请求参数**


| 名称          | 类型      | 必填  | 说明                                                                |
| ----------- | ------- | --- | ----------------------------------------------------------------- |
| `audioId`   | string  | 是   | 上一步 **upload** 返回的 **文件 id**                                      |
| `author`    | object  | 否   | 认证信息（§6.1.0）                                                      |
| `vprEnable` | boolean | 否   | 声纹/说话人区分，**默认 `false`**；为 `true` 时结果中 `**vprName**` 有语义（见 §6.1.3） |
| `hotwords`  | string  | 否   | **（本实现扩展）** 逗号分隔热词，与全局合并（§4.9）                                    |


- **请求示例**

```json
{
  "author": {
    "app_id": "1ffcdd7909cccc0ca173f99c92550468",
    "hardwareinfo": "de86caf197cbd948afd7cd9d9aea4c3d",
    "license_id": "4339f1ddf60a429286bd43d6621ae188",
    "pri_key": "fed447a715f96621110ab23d2b6c1ebd",
    "pub_key": "5b9cc87a6a567c7b6758a939e564fe72"
  },
  "audioId": "123daascgdfadfsscdeassscx"
}
```

- **成功响应**

```json
{
  "message": "",
  "result": "66piojh1244ghh856441f",
  "status": "200"
}
```

- `**result**`：**任务 id**，用于 `**asrResult` / `asrResults` 的 `taskId` / `taskIds`**。

#### 6.1.3 `POST /asr/api/v1/file/asrResult`

- **Content-Type**：`application/json`
- **请求参数**


| 名称       | 类型     | 必填  | 说明                       |
| -------- | ------ | --- | ------------------------ |
| `taskId` | string | 是   | `startAsr` 返回的 **任务 id** |
| `author` | object | 否   | 认证信息                     |


- **响应参数**


| 名称        | 类型     | 说明                                                            |
| --------- | ------ | ------------------------------------------------------------- |
| `message` | string | 错误信息                                                          |
| `result`  | string | **状态码**（见下表）                                                  |
| `data`    | array  | `**result` 为 `"0"`** 且识别完成时，为 **AsrText** 列表；否则可为 `null` 或空数组 |
| `status`  | string | HTTP 状态码字符串，如 `"200"`                                         |


`**result` 状态码（字符串）**


| 取值     | 含义                                      |
| ------ | --------------------------------------- |
| `"0"`  | 识别完成，可读取 `data`                         |
| `"1"`  | 识别中，**继续轮询**                            |
| `"2"`  | 文件上传成功（中间态，部分实现会返回；客户端继续轮询直至 `"0"` 或失败） |
| `"3"`  | 开启任务成功（中间态；客户端继续轮询）                     |
| `"-1"` | **任务出错**（详见 `message`）                  |


**AsrText（`data` 元素）**


| 名称            | 类型     | 说明                                                 |
| ------------- | ------ | -------------------------------------------------- |
| `sentence_id` | int    | 已返回句/字数量（与上游文档一致）                                  |
| `status_code` | int    | 单句完成通常为 `0`                                        |
| `begin_time`  | int    | 本句开始时间偏移，**毫秒**（相对整段识别起点）                          |
| `end_time`    | int    | 本句结束时间偏移，**毫秒**                                    |
| `text`        | string | 识别文本                                               |
| `timespan`    | long   | 服务端返回时间戳，可用于计算中间延时                                 |
| `vprName`     | string | 说话人编号；`**vprEnable` 为 `true`** 时返回，如 `说话人1`、`说话人2` |


**完成示例**

```json
{
  "message": "",
  "data": [
    {
      "sentence_id": 1,
      "status_code": 0,
      "begin_time": 0,
      "end_time": 3370,
      "text": "测试123",
      "vprName": "说话人1"
    },
    {
      "sentence_id": 2,
      "status_code": 0,
      "begin_time": 3370,
      "end_time": 6500,
      "text": "测试123",
      "vprName": "说话人2"
    }
  ],
  "result": "0",
  "status": "200"
}
```

**失败示例（`result` 为 `"-1"`）**

```json
{
  "message": "语音识别失败",
  "data": null,
  "result": "-1",
  "status": "200"
}
```

#### 6.1.4 `POST /asr/api/v1/file/asrResults`（多 `taskId` 一次查询）

- **Content-Type**：`application/json`
- **请求参数**


| 名称        | 类型              | 必填  | 说明       |
| --------- | --------------- | --- | -------- |
| `taskIds` | array of string | 是   | 任务 id 列表 |
| `author`  | object          | 否   | 认证信息     |


- **请求示例**

```json
{
  "author": {
    "app_id": "1ffcdd7909cccc0ca173f99c92550468",
    "hardwareinfo": "de86caf197cbd948afd7cd9d9aea4c3d",
    "license_id": "4339f1ddf60a429286bd43d6621ae188",
    "pri_key": "fed447a715f96621110ab23d2b6c1ebd",
    "pub_key": "5b9cc87a6a567c7b6758a939e564fe72"
  },
  "taskIds": ["66piojh1244ghh856441f", "83piodftfhghh856441f"]
}
```

- **响应**：顶层仍为 `**message` / `result` / `status`**；`**data**` 为 **TaskRes** 列表。

**TaskRes**


| 名称         | 类型     | 说明                                                                          |
| ---------- | ------ | --------------------------------------------------------------------------- |
| `taskId`   | string | 任务 id                                                                       |
| `response` | object | 与该任务对应的 **单任务轮询结果**，结构与 **§6.1.3** 相同（含 `message`、`result`、`data`、`status`） |


`**response.result`**：`"0"` 完成、`"1"` 识别中（继续轮询）、`"-1"` 出错。

**顶层 `result`**：批量接口中可为空字符串或聚合状态，**以各 `response.result` 为准**（与上游示例一致）。

#### 6.1.5 内部诊断与 `E` 码映射（实现参考，非对外契约）

日志、运维与 **仅本服务** 的管理 API 可使用 **§8** 中的 `**E40xxx` / `E50xxx`** 枚举；**对外离线 JSON 仍必须**以 §6.1.0～§6.1.4 的 `**message` / `result`（字符串）/ `status`** 与 AsrText 为准。映射示例：队列满 → `message`「离线任务队列已满」+ `result` `"-1"` 或 HTTP 429 + 网关约定；推理失败 → `message` 说明原因 + `result` `"-1"`。


| 场景                      | 建议内部码               | 对外表现（与《音频文件识别》兼容）                                        |
| ----------------------- | ------------------- | -------------------------------------------------------- |
| 不支持的格式 / 过大 / 过长        | `E40001`～`E40003`   | `message` 非空，`status`≠`"200"` 或 `result`=`"-1"`（与网关策略一致） |
| `audioId` / `taskId` 无效 | `E40006` / `E40401` | 同上                                                       |
| 队列满 / 并发超限              | `E42901`            | `message` 说明原因；`result`=`"-1"` 或 HTTP 层 429              |
| 推理失败                    | `E50001`            | `message` 说明原因，`result`=`"-1"`                           |


---

### 6.2 实时识别 `GET /asr/api/v1/stream`（WebSocket）

用于将**麦克风（或模拟麦克风的文件流）采集的音频实时转写为文字**。协议为 **WebSocket**；路径为 `**ws(s)://<host>/asr/api/v1/stream`**（`<host>` 由部署环境决定）。**消息体为 JSON 的帧均为文本帧**；音频为**二进制帧**。

#### 6.2.1 连接建立

```
GET /asr/api/v1/stream
Upgrade: websocket
Connection: Upgrade
```

生产环境推荐使用 `**wss://**`。客户端宜设置 `**binaryType = "arraybuffer"**`（与上游示例一致）。

#### 6.2.2 认证与初始化（首条文本 JSON）

WebSocket **连接成功后**，先发送 **一条** JSON 文本，完成认证与初始化。


| 名称           | 类型     | 说明                                                                                                           |
| ------------ | ------ | ------------------------------------------------------------------------------------------------------------ |
| `type`       | int    | 固定 `**1100`**                                                                                                |
| `samplerate` | int    | 采样率，**仅支持 `16000`**                                                                                          |
| `micName`    | string | 麦克风名称；**下行结果中的 `name` 与该字段一致**，便于多路展示与区分                                                                     |
| `bit`        | int    | 采样位数，**目前仅支持 `16`**                                                                                          |
| `audioType`  | string | `"opus"` 或 `**"pcm"**`（默认 `**pcm**`）                                                                         |
| `hotwordId`  | string | 热词 id（与热词服务侧约定，见 §4.9）                                                                                       |
| `modelId`    | string | 模型 id                                                                                                        |
| `courtId`    | string | 法庭 id，**可选**                                                                                                 |
| `caseNo`     | string | 案件 id，**可选**                                                                                                 |
| `author`     | object | 授权信息；见下表。**未激活**时平台可自动激活；`**hardwareId` 不可共用**——应传**用户级**标识，否则同一 `hardwareId` 多连接会触发**防串音**（仅保留音量最大一路的识别结果）。 |


`**author` 对象（可选字段以实现为准）**


| 名称            | 类型     | 说明                    |
| ------------- | ------ | --------------------- |
| `courtName`   | string | 客户名                   |
| `roomName`    | string | 法庭 / 房间号等             |
| `productName` | string | 产品名称                  |
| `hardwareId`  | string | 硬件 / 设备指纹（**勿多用户共用**） |
| `remark`      | string | 备注                    |


**请求示例**

```json
{
  "type": 1100,
  "author": {
    "courtName": "浙江省高级人民法院",
    "roomName": "1907",
    "productName": "输入法",
    "hardwareId": "65294a1f5a464a64b17b052acff8fd33",
    "remark": "备注"
  },
  "hotwordId": "5ecf673d2b07c345298221c1",
  "modelId": "5e124673d2b07c3q4434144rasr",
  "audioType": "pcm",
  "bit": 16,
  "micName": "说话人01",
  "samplerate": 16000
}
```

#### 6.2.3 认证响应（文本 JSON）


| 情况  | JSON                                                 |
| --- | ---------------------------------------------------- |
| 成功  | `{"code":2100,"msg":""}`（实现可额外带 `headtype: 2100`，与 `code` 同值，供旧版客户端解析） |
| 失败  | `{"code":2101,"msg":"音频格式不支持"}`（同上可有 `headtype: 2101`） |


仅当 `**code == 2100**` 后，客户端再发送**二进制音频**。

#### 6.2.4 发送音频（二进制）

认证成功后，将麦克风采集的音频以 **WebSocket 二进制帧**逐帧发送。`**audioType`** 为 `**pcm**` 时，为 **PCM 原始字节**（与 `sampleRate`/`bit` 一致）；为 `**opus`** 时为 **Opus 编码帧**（以实现与上游约定为准）。

- **单次发送至少 40 ms 音频**：`16000 Hz × 16 bit × 单声道` 下为 `**1280` 字节**（`16000 × 2 × 0.04`）。  
- 若用**文件流**模拟麦克风，可按上游示例节奏（如每 **125 ms** 发送 **4 KB**）分片发送。  
- 服务端可在内部再按 **§7** `stream.chunk_size`（如 1920 B）做缓冲，**不改变**客户端上述最小帧约定。

#### 6.2.5 下行识别结果（文本 JSON）

在 `**onmessage`** 中解析 **JSON 文本帧**（与认证应答、识别结果共用通道，需根据 `**code`** 区分）。


| 名称            | 类型     | 说明                                                    |
| ------------- | ------ | ----------------------------------------------------- |
| `code`        | int    | `**2300**`：语音识别结果；`**2301**`：语音识别失败                   |
| `msg`         | string | 成功或失败信息                                               |
| `name`        | string | 与发送 **1100** 时的 `**micName`** 一致                      |
| `sentence_id` | int    | 已返回句/字数量                                              |
| `status_code` | int    | `**1**`：当前一句**识别过程中**（中间结果）；`**0`**：当前一句**识别完整**（完整句） |
| `begin_time`  | int    | 本句开始相对**开始识别**的时间偏移，**毫秒**                            |
| `end_time`    | int    | 本句结束相对**开始识别**的时间偏移，**毫秒**                            |
| `text`        | string | 识别文本                                                  |
| `timespan`    | long   | 服务端返回时的时间戳，可用于计算中间延时                                  |


**结果示例**

```json
{
  "code": 2300,
  "name": "角色1",
  "sentence_id": 1,
  "status_code": 0,
  "begin_time": 0,
  "end_time": 3370,
  "text": "测试123",
  "timespan": 1556662266500
}
```

> **与离线 AsrText 的 `status_code` 语义不同**：离线 **§6.1.3** 中单句完成常用 `status_code: 0` 表示「整句条目」；**实时流** 本表 `**1` / `0`** 表示**句内过程 vs 句末完整**，客户端勿混用两套语义。

#### 6.2.6 结束与断开

**直接断开 WebSocket** 即可结束识别。为确保**尾段结果**已出尽，建议在断开前发送约 **5 s**、内容为**全 0** 的音频流（与《实时流音频识别》说明一致），再关闭连接。

#### 6.2.7 上游示例与字段名勘误

《实时流音频识别》文末示例脚本中，在 `**onmessage`** 里误写为判断 `**headtype == 2300**`。**规范以本节为准**：识别结果帧以字段 `**code`**（`2300` / `2301`）为准。本服务在结果与认证应答中**同时**下发与 `code` 同值的 `**headtype**` 字段，便于仅按旧示例判断 `headtype` 的客户端仍能工作。另，示例中 `mdoelId` 为 `**modelId`** 的笔误，客户端应使用 `**modelId**`。

#### 6.2.8 实现扩展（非对外契约）

- **逗号分隔热词字符串**：若服务端需支持 **§4.9** 与离线一致的 `**hotwords`** 注入，可作为**扩展**（例如额外文本帧或自定义头），**不得**与 `**type:1100`** 标准字段冲突。  
- `**requestId**`、网关 trace 等：可附加在下行 JSON 中，**非**《实时流音频识别》必填项。

#### 6.2.9 兼容旧版《实时音频流识别》双帧 head/data（可选）

部分历史文档约定 **head** 与 **data** 分开发送（多线程发送需加锁）。本服务在保留 **§6.2.2 单条 `type:1100` 认证** 与 **§6.2.4 直接发二进制音频** 的前提下，**同时**支持：

| 步骤 | 旧版约定 | 本服务行为 |
| --- | --- | --- |
| 认证 | 先发文本 `{"headtype":1100}`，再发一条 JSON（`samplerate`、`micName`、`bit`、`audioType` 等，与 §6.2.2 字段一致；亦可合并为**单条**含 `headtype:1100` 与上述字段） | 解析后与 `type:1100` 单帧等价；`sameplerate` 拼写错误亦兼容为采样率 |
| 音频 | 每段前先发 `{"headtype":1300}`，再发该段 **PCM 二进制** | 收到 `headtype:1300` 后忽略，仅处理随后的二进制；**未**带 `1300` 而直接发二进制亦接受（与 §6.2.4 一致） |
| 结束 | 文本 `{"headtype":1200}`，或直接断开；仍兼容文本 `{"type":1102}`（见实现） | 刷尾段后结束会话 |

下行 JSON 仍以 **`code` 为主**；`headtype` 为与 `code` 同值的兼容字段（见 §6.2.7）。

---

### 6.3 健康检查接口

```
GET /health
```

```json
{
  "status": "ok",
  "version": "1.0.0",
  "uptime_seconds": 86400,
  "model": {
    "name": "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx",
    "vad": "speech_fsmn_vad_zh-cn-16k-common-onnx",
    "punc": "punc_ct-transformer_cn-en-common-vocab471067-large-onnx"
  },
  "engine_pool": {
    "total": 4,
    "idle": 2,
    "in_use": 2,
    "wait_queue": 0
  },
  "stats": {
    "total_requests": 15000,
    "total_errors": 3,
    "avg_latency_ms": 450,
    "active_ws_sessions": 5
  }
}
```

---

### 6.4 测试页面

为便于开发联调与人工验收，服务提供**内置静态测试页**，在同一进程内通过 HTTP 暴露，用于验证 **离线整段转写** 与 **实时流式转写** 两条链路（不替代自动化测试）。

#### 访问与部署约定


| 项    | 约定                                                               |
| ---- | ---------------------------------------------------------------- |
| URL  | `GET /test` 或 `GET /test/`（实现二选一，文档以 `/test` 为准）                 |
| 静态资源 | 单页 HTML（可内联 CSS/JS，或 `embed` 嵌入），随二进制发布；禁止依赖外网 CDN（离线环境可运行）      |
| 生产环境 | 默认**可关闭**（配置项如 `server.enable_test_page: false`）；开启时建议仅内网或配合网关鉴权 |


#### 页面结构

- **双区域 Tab 或左右分栏**：「离线转写」「实时转写」，互不阻塞（离线用 HTTP，实时用独立 WebSocket）。
- **公共区**：服务基址输入框（默认 `window.location.origin`）、连接状态指示、`/health` 快捷检测结果（可选）。

**离线转写区**

- 控件：文件选择（`accept` 含 wav/pcm/mp3 等）；可选 **热词**（扩展：`startAsr` 请求体 `hotwords`）。
- 行为：  
  1. `POST /asr/api/v1/file/upload` 上传，得到 `**result` 为文件 id**（及 `message`/`status`）；
  2. `POST /asr/api/v1/file/startAsr`，`audioId` 填上一步 `result`，可选 `hotwords`、`vprEnable`；得到 `**result` 为 taskId**；
  3. 轮询 `POST /asr/api/v1/file/asrResult`，`taskId` 同上，直到 `**result === "0"`**（字符串）且 `data` 非空；
  4. 将 `data` 数组以列表或时间轴展示 `sentence_id` / `begin_time` / `end_time` / `text` / `vprName`（毫秒时间轴）。
- 错误：若 `**result === "-1"**` 或 `message` 非空，展示 `message`；轮询中 `result` 为 `"1"`/`"2"`/`"3"` 时继续轮询。

**实时转写区**

- 控件：开始/停止麦克风；可选 `modelId`、`courtId`、`caseNo`、`hotwordId`、`author`；展示 WS URL `ws(s)://<host>/asr/api/v1/stream`。
- 行为：
  1. 建立 WebSocket 至 `GET /asr/api/v1/stream`，`binaryType = "arraybuffer"`；
  2. 发送**一条**文本 JSON：`{"type":1100,"samplerate":16000,"bit":16,"audioType":"pcm","micName":"说话人",...}`（§6.2.2）；等待 `**{"code":2100,"msg":""}`**；
  3. 从 `MediaStream` 采集音频，下混单声道、重采样 16 kHz；每帧 **至少 1280 字节**（40 ms）或以 **4 KB / 125 ms** 等节奏发送 **Binary**（§6.2.4）；
  4. 结束：可选先发送约 **5 s 全 0** 音频，再 **断开连接**（§6.2.6）；
  5. 解析 **文本帧 JSON**：`**code === 2300`** 或 `**2301**`，展示 `text`、`begin_time`、`end_time`、`name`、`sentence_id`、`status_code`、`timespan`、`msg` 等。
- 权限：使用 `getUserMedia` 需在安全上下文（HTTPS 或 localhost）；页面需明确提示浏览器权限与浏览器兼容性。

#### 与接口文档的对应关系


| 测试页能力            | 协议                                                              | 文档章节   |
| ---------------- | --------------------------------------------------------------- | ------ |
| 上传 → 排队 → 轮询整段识别 | `POST .../file/upload`、`.../file/startAsr`、`.../file/asrResult` | §6.1   |
| 多任务批量轮询（可选）      | `POST .../file/asrResults`                                      | §6.1.4 |
| 麦克风流式识别          | WebSocket `GET .../asr/api/v1/stream`（`type:1100` + 二进制）        | §6.2   |
| 可选：探活            | `GET /health`                                                   | §6.3   |


#### 非功能要求

- **无密钥**：测试页不向浏览器下发 API Key；若未来接入鉴权，通过网关或 Cookie 会话，不在文档中展开。
- **日志**：前端仅 `console` 调试信息；不在页面持久化用户音频。
- **实现参考路径**（可选）：`web/test/index.html` 或 `internal/server/static/test.html`，由 HTTP 路由注册 `http.FileServer` 或 `embed.FS` 提供。

---

## 7. 配置规范

默认 ONNX 模型目录名与选型约定见 §1.4。

```yaml
# configs/config.yaml
# ========================================
# 配置项与消费组件映射说明：
#   server.*       → Server (HTTP/WS 启动参数、测试页 §6.4)
#   model.*        → EnginePool, ASREngine（onnxruntime_go / ONNX，§1.5）
#   model.paraformer.*        → 离线 ASR
#   model.paraformer_online.* → 实时 ASR（encoder+decoder ONNX，§4.2）
#   model.feature.* → FeatureExtractor (Fbank 参数)
#   audio.*        → AudioProcessor (解码校验、FFmpeg 转码 §4.3)
#   stream.*       → StreamSession, StreamSessionManager
#   vad.*          → StreamingVAD（阈值/帧逻辑）；FSMN 权重见 model.vad（onnxruntime_go，§1.5）
#   hotwords.*     → HotwordManager（文件基线 + upload/startAsr/WS 扩展合并，§4.9）
#   log.*          → 全局 Logger
#   metrics.*      → Metrics (Prometheus)
# ========================================
server:
  host: "0.0.0.0"
  port: 8080
  enable_test_page: true     # 是否提供 GET /test 内置测试页（§6.4）；生产建议 false
  read_timeout: 30s          # HTTP 读超时
  write_timeout: 120s        # HTTP 写超时（长音频）
  idle_timeout: 300s         # WebSocket 空闲超时
  max_connections: 1000      # 最大并发连接
  tls:
    enabled: false
    cert_file: ""
    key_file: ""

model:
  # 模型路径（支持绝对路径和相对路径）；目录名与 §1.4 一致
  paraformer:
    # 离线 ASR：speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx
    onnx: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx/model.onnx"
    tokens: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx/tokens.txt"
    cmvn: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-onnx/am.mvn"
  paraformer_online:
    # 实时 ASR（与 FunASR C++ 一致：encoder + decoder 双 ONNX，见 §4.2「流式 Paraformer」）
    encoder_onnx: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx/model.onnx"
    decoder_onnx: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx/decoder.onnx"
    config: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx/config.yaml"
    tokens: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx/tokens.txt"
    cmvn: "./models/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx/am.mvn"
    # 流式 CIF 帧块 {前掩, 中, 尾}，对应 FunASROnlineInit chunk_size；勿与 stream.chunk_size（字节）混淆
    frame_chunk: [5, 10, 5]
  vad:
    # VAD：speech_fsmn_vad_zh-cn-16k-common-onnx（离线 DetectVAD 与 StreamingVAD 共用，onnxruntime_go，§4.6）
    onnx: "./models/speech_fsmn_vad_zh-cn-16k-common-onnx/model.onnx"
  punc:
    # 分句 + 标点：punc_ct-transformer_cn-en-common-vocab471067-large-onnx
    onnx: "./models/punc_ct-transformer_cn-en-common-vocab471067-large-onnx/model.onnx"
    vocab: "./models/punc_ct-transformer_cn-en-common-vocab471067-large-onnx/vocab.txt"

  # 引擎配置 → EnginePool 消费
  asr_pool_size: 0         # 0 = 自动 (runtime.NumCPU()，建议 Ncpu×1.5) → EnginePool.maxSize；旧键 num_workers 仍兼容
  execution_provider: "cpu"  # "cpu" | "cuda" → ASREngine 创建时传入
  intra_op_threads: 4        # → onnxruntime_go / ONNX Runtime SessionOptions
  inter_op_threads: 1        # → onnxruntime_go / ONNX Runtime SessionOptions

  # 特征配置（与模型对齐）
  feature:
    sample_rate: 16000
    num_mels: 80
    frame_length_ms: 25
    frame_shift_ms: 10
    fft_size: 512
    fmin: 0
    fmax: 8000
    preemph: 0.97
    window: "hamming"

audio:
  max_duration: 600s
  max_file_size: 104857600   # 100MB
  # 与实现：离线上传扩展名见 internal/offline/store.go inferFormat；含常见视频（FFmpeg 抽音轨）
  supported_formats: ["wav", "pcm", "mp3", "m4a", "aac", "ogg", "flac", "opus", "mp4", "mov", "mkv", "webm", "avi", "flv", "wmv", "mpeg", "ts"]
  default_format: "pcm"      # 实时模式默认格式
  ffmpeg:
    enabled: true            # 是否允许通过 FFmpeg 做格式转换；false 时仅原生可解格式
    binary: "ffmpeg"         # 可执行文件路径或名称（依赖 PATH）
    timeout: 90s             # 单次转码超时，应 ≤ server.write_timeout

stream:
  chunk_size: 1920           # 字节：服务端内部 PCM 缓冲块；客户端最小帧 1280 B（40ms），见 §6.2.4。流式 ASR 的 CIF chunk 为 model.paraformer_online.frame_chunk（帧），见 §4.2
  silence_timeout: 1500ms    # 静音断句阈值
  max_speech_duration: 30s   # 单句最大时长
  max_buffer_duration: 60s   # 环形缓冲区最大时长
  partial_interval: 300ms    # partial 结果推送间隔
  max_sessions: 200          # 最大并发 WS 会话

vad:
  threshold: 0.5
  min_speech_ms: 250
  min_silence_ms: 500        # 断句静音阈值
  max_speech_ms: 30000

hotwords:
  enabled: true
  file: "./configs/hotwords.txt"
  # 格式: 每行一个 "词语 分数"
  # 例: 人工智能 1.5
  reload_interval: 60s       # 热词文件自动重载间隔
  merge_with_request: true   # 是否与离线/实时接口传入的热词合并（§4.9）；false 则仅用文件
  max_extra_words: 200       # 单次请求或单 WS 会话允许追加的接口热词最大条数
  max_total_chars: 8192      # 上述接口热词拼接后总字符上限（防滥用）

log:
  level: "info"              # debug | info | warn | error
  format: "json"             # json | text
  output: "stdout"           # stdout | file
  file_path: "./logs/asr-server.log"

metrics:
  enabled: true
  port: 9090                 # Prometheus metrics 端口
  path: "/metrics"
```

---

## 8. 错误处理规范

### 8.1 错误分层体系

错误分为三类，每类有不同的处理策略和重试规则：

```
┌─────────────────────────────────────────────────┐
│ 客户端错误 (4xxxx)                               │
│ 格式错误、参数错误、音频损坏                       │
│ → 返回错误码，不重试                              │
├─────────────────────────────────────────────────┤
│ 可恢复服务错误 (51xxx)                            │
│ 推理超时、队列超时、暂时引擎故障                    │
│ → 有限重试（最多1次），换引擎实例                  │
│ → 标记引擎为 Degraded                            │
├─────────────────────────────────────────────────┤
│ 致命系统错误 (52xxx)                              │
│ 模型损坏、shape 不匹配、词表缺失、OOM、panic       │
│ → 不重试，标记引擎为 Dead，从池移除                │
│ → 异步重建新引擎                                  │
│ → 告警通知                                       │
└─────────────────────────────────────────────────┘
```

**与 §6 对齐**：**离线**对外契约以 **《音频文件识别》** 为准 `**message` / `result`（字符串）/ `status`**（§6.1）；失败时 `**result` 为 `"-1"**` 或 `message` 非空等，见 §6.1.3；内部 `Err*` 仍可映射为 `**E40xxx`/`E50xxx**` 供日志与运维（§6.1.5）。**实时**对外以 **《实时流音频识别》** 为准：认证 `**code:2100/2101`**，结果 `**code:2300/2301**` 与 `**msg**`（§6.2）；下文 **WebSocket** 行若提及 `backpressure`，视为**会话内部或适配层**语义。

### 8.2 错误传递

```go
// 所有组件使用 fmt.Errorf + %w 包装错误
func (e *ASREngine) Recognize(ctx context.Context, features [][]float32) (*RecognizeResult, error) {
    defer func() {
        if r := recover(); r != nil {
            // panic 转为致命错误
            e.MarkDead(fmt.Sprintf("panic: %v", r))
        }
    }()
    // ...
    if err := e.paraformer.session.Run(...); err != nil {
        return nil, fmt.Errorf("%w: onnx run: %v", ErrInferenceFailed, err)
    }
    // ...
}

// 使用 errors.Is / errors.As 判断错误类型

// === 客户端错误 (4xxxx) ===
var (
    ErrUnsupportedFormat   = errors.New("unsupported audio format")           // 40001
    ErrAudioTooLarge       = errors.New("audio file too large")               // 40002
    ErrAudioTooLong        = errors.New("audio duration exceeds limit")      // 40003
    ErrAudioDecodeFailed   = errors.New("audio decode failed")               // 40004
    ErrMissingParam        = errors.New("missing required parameter")        // 40005
    ErrInvalidPCMData      = errors.New("invalid PCM int16 data")            // 40006
    ErrUnknownCommand      = errors.New("unknown command type")              // 40007（与 40003 音频时长超限区分）
)

// === 可恢复服务错误 (51xxx) ===
var (
    ErrEnginePoolExhausted = errors.New("engine pool exhausted")             // 51001
    ErrQueueFull           = errors.New("request queue full")                // 51002
    ErrInferenceTimeout    = errors.New("inference timeout")                 // 51003
    ErrBufferOverflow      = errors.New("audio buffer overflow")             // 51004
)

// === 致命系统错误 (52xxx) ===
var (
    ErrInferenceFailed     = errors.New("inference failed")                  // 52001
    ErrInvalidInput        = errors.New("invalid input data")                // 52002
    ErrModelCorrupted      = errors.New("model state corrupted")             // 52003
    ErrSessionNotFound     = errors.New("session not found")                 // 42001
    ErrSessionExpired      = errors.New("session expired")                   // 42002
)

// isRecoverable 判断错误是否可重试
func isRecoverable(err error) bool {
    return errors.Is(err, ErrInferenceTimeout) ||
           errors.Is(err, ErrEnginePoolExhausted)
}

// isFatal 判断错误是否致命（需要标记引擎 dead）
func isFatal(err error) bool {
    return errors.Is(err, ErrInferenceFailed) ||
           errors.Is(err, ErrModelCorrupted) ||
           errors.Is(err, ErrInvalidInput)
}
```

### 8.3 恢复策略


| 错误场景           | 类别  | 处理策略                           |
| -------------- | --- | ------------------------------ |
| 音频格式不支持        | 客户端 | 返回 40001 错误，不重试                |
| PCM 解码失败       | 客户端 | 返回 40006 错误，不重试                |
| 参数缺失/无效        | 客户端 | 返回 40005 错误，不重试                |
| 单次推理超时         | 可恢复 | 换引擎重试一次，仍失败返回 51003            |
| 引擎池暂时耗尽        | 可恢复 | 排队等待（可配超时），超时返回 51001          |
| 引擎推理返回错误       | 可恢复 | 标记 Degraded，换引擎重试一次            |
| 队列满            | 可恢复 | 返回 429，建议客户端降速或稍后重试            |
| WebSocket 音频过快 | 可恢复 | 发送 backpressure 提示，丢弃旧 partial |
| 推理 panic       | 致命  | recover() 捕获，标记引擎 Dead，异步重建    |
| 模型 shape 不匹配   | 致命  | 标记引擎 Dead，不重试，告警通知             |
| 词表/CMVN 文件缺失   | 致命  | 启动时检测，直接拒绝启动                   |
| 内存水位过高         | 致命  | 提前限流：拒绝新请求、缩小队列、触发降级模式         |
| WebSocket 异常断开 | —   | 清理会话资源（无需归还引擎），关闭连接            |


### 8.4 引擎池健康检查与坏死剔除

```go
// PutWithCheck 归还引擎时附带错误检查
func (p *EnginePool) PutWithCheck(e *ASREngine, err error) {
    if err != nil && isFatal(err) {
        // 致命错误：标记 dead，不归还，触发重建
        e.MarkDead(err.Error())
        p.metrics.totalDead.Add(1)
        go p.RebuildEngine(context.Background())
        return
    }
    if err != nil && isRecoverable(err) {
        // 可恢复错误：增加错误计数
        e.errCount++
        if e.errCount >= p.maxConsecErrors {
            e.MarkDead("consecutive errors exceeded threshold")
            p.metrics.totalDead.Add(1)
            go p.RebuildEngine(context.Background())
            return
        }
    }
    if !e.dead {
        // 正常归还
        e.errCount = 0 // 重置计数
        e.lastUsedAt = time.Now()
        p.pool <- e
    }
}

// RebuildEngine 异步重建引擎
func (p *EnginePool) RebuildEngine(ctx context.Context) {
    engine, err := p.createFn()
    if err != nil {
        // 重建失败，告警
        log.Errorf("engine rebuild failed: %v", err)
        return
    }
    engine.Warmup(ctx)
    p.pool <- engine
    p.metrics.totalRebuilt.Add(1)
}
```

### 8.5 内存水位监控

```go
// MemoryMonitor 内存水位监控
type MemoryMonitor struct {
    warningThreshold  float64 // 警告阈值，默认 0.8
    criticalThreshold float64 // 严重阈值，默认 0.9
    currentUsage      atomic.Float64
}

func (m *MemoryMonitor) Check() MemoryStatus {
    var mem runtime.MemStats
    runtime.ReadMemStats(&mem)
    usage := float64(mem.Alloc) / float64(mem.Sys)
    m.currentUsage.Store(usage)

    switch {
    case usage >= m.criticalThreshold:
        // 严重水位：拒绝新请求，缩小队列，触发 GC
        return MemoryStatus{Level: Critical, Action: Reject}
    case usage >= m.warningThreshold:
        // 警告水位：限流，优先处理实时请求
        return MemoryStatus{Level: Warning, Action: Throttle}
    default:
        return MemoryStatus{Level: Normal}
    }
}
```

---

## 9. 性能与扩展

### 9.1 性能基准参考


| 场景         | 指标           | 目标值                      |
| ---------- | ------------ | ------------------------ |
| 离线 10s 音频  | 首包延迟         | < 2s                     |
| 离线 60s 音频  | 总耗时          | < 8s (RTF < 0.13)        |
| 实时识别       | 端到端延迟        | < 500ms (从语音结束到返回 final) |
| 实时 partial | 推送延迟         | < 300ms                  |
| 并发连接       | 最大 WS 连接     | 200+ (单机)                |
| 离线吞吐       | QPS (10s 音频) | 50+ (4核)                 |


### 9.2 水平扩展方案

```
                  ┌──────────┐
                  │ Nginx /  │
                  │ LB       │
                  └────┬─────┘
           ┌───────────┼───────────┐
           ▼           ▼           ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐
    │ ASR Pod  │ │ ASR Pod  │ │ ASR Pod  │
    │ (CPU+    │ │ (CPU+    │ │ (GPU+    │
    │  ONNX)   │ │  ONNX)   │ │  ONNX)   │
    └──────────┘ └──────────┘ └──────────┘

WebSocket 注意:
  - 使用 sticky session 保证同一连接路由到同一 Pod
  - 或使用 WebSocket 代理协议（如 nginx 的 ws + ip_hash）
```

### 9.3 可选扩展


| 扩展      | 实现方式                                               |
| ------- | -------------------------------------------------- |
| GPU 加速  | ONNX Runtime CUDA/cuDNN EP，改 execution_provider 配置 |
| gRPC 接口 | 添加 protobuf 定义，实现 Bidirectional Streaming          |
| 说话人分离   | 集成 CAM++ speaker verification 模型                   |
| 语言检测    | 集成语言识别模型，自动切换 ASR 模型                               |
| 模型热更新   | 引擎池滚动替换：创建新引擎 → 替换旧引擎 → 销毁旧引擎                      |
| 分布式追踪   | 接入 OpenTelemetry，记录推理链路                            |


### 9.4 性能优化要点

#### sync.Pool 内存复用

```go
// PCM chunk buffer 池
var pcmBufferPool = sync.Pool{
    New: func() interface{} {
        b := make([]float32, 0, 320) // 20ms @16kHz
        return &b
    },
}

// 特征矩阵池
var featureMatrixPool = sync.Pool{
    New: func() interface{} {
        m := make([][]float32, 0, 300) // ~3s 预估帧数
        return &m
    },
}

// 使用方式
func getPcmBuffer() *[]float32 {
    return pcmBufferPool.Get().(*[]float32)
}
func putPcmBuffer(b *[]float32) {
    *b = (*b)[:0] // 重置长度，保留容量
    pcmBufferPool.Put(b)
}
```

#### Fbank 特征提取性能对比


| 实现方式                   | 性能 (相对)   | SIMD      | CGO | 精度对齐                 |
| ---------------------- | --------- | --------- | --- | -------------------- |
| CGO Kaldi-native-fbank | 1.0x (基准) | ✅ AVX/SSE | 是   | 与 FunASR Python 完全一致 |
| Go 原生实现                | ~3-5x 慢   | ❌         | 否   | 需严格对齐参数              |
| ONNX 内嵌预处理             | ~1.2x     | ✅         | 否   | 取决于导出配置              |


> **推荐**：生产环境使用 CGO Kaldi-native-fbank；交叉编译或纯 Go 部署时使用 Go 原生实现。

#### 标点异步化

```
识别完成 → 返回 final（不含标点）→ 客户端立即展示
                ↓ (后台)
            借引擎 → 标点恢复 → 推送 punc_corrected → 客户端更新显示
```

标点恢复不阻塞核心识别路径，减少 final 端到端延迟。

#### 长音频分段增量推理

```
60s 音频
  ├─ VAD 切分: [seg1(5s)] [seg2(8s)] [seg3(3s)] ...
  ├─ 逐段推理（串行，但每段推理完立即释放引擎）
  └─ 内存峰值 = max(seg1 + seg2, seg2 + seg3) 而非 整段60s
```

---

## 10. 说话人分离 (Speaker Diarization)

### 10.1 设计目标

- 识别"谁在说话"（说话人分离）
- 对说话人进行聚类标注（S1, S2, S3...）
- 支持**纯 Go 实现**，不依赖 Python

### 10.2 整体方案

```
VAD 语音段 → ECAPA-TDNN (ONNX) 提取 embedding → 在线聚类 → 说话人标签
```


| 步骤              | 技术                | 说明               |
| --------------- | ----------------- | ---------------- |
| 1. Embedding 提取 | ECAPA-TDNN (ONNX) | 每个语音段提取一个固定维度向量  |
| 2. 相似度计算        | 余弦相似度             | 快速判定是否同一说话人      |
| 3. 在线聚类         | 增量聚类算法            | 实时模式下逐段处理，无需全局重算 |
| 4. 标签分配         | S1/S2/S3...       | 按首次出现顺序编号        |


### 10.3 核心数据结构

```go
package diarization

// Speaker 表示一个已识别的说话人
type Speaker struct {
    ID        string       // "S1", "S2", ...
    Embedding Embedding    // 当前 embedding（会随新数据更新）
    SegmentCount int       // 已关联的语音段数
    FirstSeen time.Time
}

// Embedding 说话人向量（通常 192 维）
type Embedding []float32

// SpeakerCluster 在线聚类器
type SpeakerCluster struct {
    speakers      []*Speaker
    threshold     float64       // 相似度阈值，默认 0.75~0.85
    minSegments   int           // 说话人最少段数（过滤噪音），默认 2
    updateAlpha   float64       // embedding 更新权重，默认 0.7 old + 0.3 new
    mu            sync.RWMutex
}

// DiarizationResult 单段分离结果
type DiarizationResult struct {
    Segment    SpeechSegment
    SpeakerID  string
    Confidence float64
}
```

### 10.4 ECAPA-TDNN Embedding 提取

与主 ASR 相同，`EmbeddingExtractor` 中 `*ort.Session` 由 **onnxruntime_go** 创建（§1.5）。

```go
type EmbeddingExtractor struct {
    session    *ort.Session
    inputName  string
    outputName string
    dim        int           // embedding 维度（通常 192）
}

// Extract 从一段语音提取 speaker embedding
// 输入: pcm []float32 (16kHz, 单声道)
// 输出: Embedding (归一化后的 float32 向量)
func (e *EmbeddingExtractor) Extract(ctx context.Context, pcm []float32) (Embedding, error) {
    // 1. 预处理: 与模型训练对齐的 fbank 特征提取
    //    注意: speaker 模型可能使用不同的 fbank 参数（如 80 维, 25ms/10ms）
    features := extractFbankForSpeaker(pcm)

    // 2. ONNX 推理
    inputShape := ort.NewShape(1, int64(len(features)), int64(len(features[0])))
    tensor, _ := ort.NewTensor(ort.NewFloatingPointData[float32](flatten(features)), inputShape)
    output, err := e.session.Run(ort.NewRuntimeValue(e.inputName, tensor))
    if err != nil {
        return nil, err
    }

    // 3. L2 归一化
    emb := output[0].GetData().([]float32)
    return l2Normalize(emb), nil
}

// l2Normalize L2 归一化
func l2Normalize(v []float32) Embedding {
    var norm float32
    for _, x := range v {
        norm += x * x
    }
    norm = float32(math.Sqrt(float64(norm)))
    if norm == 0 {
        return v
    }
    result := make(Embedding, len(v))
    for i, x := range v {
        result[i] = x / norm
    }
    return result
}
```

### 10.5 在线聚类算法

```go
// CosineSimilarity 余弦相似度
func CosineSimilarity(a, b Embedding) float64 {
    if len(a) != len(b) {
        return 0
    }
    var dot, normA, normB float64
    for i := range a {
        dot += float64(a[i]) * float64(b[i])
        normA += float64(a[i]) * float64(a[i])
        normB += float64(b[i]) * float64(b[i])
    }
    if normA == 0 || normB == 0 {
        return 0
    }
    return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

// Identify 识别一段语音的说话人（增量聚类）
func (c *SpeakerCluster) Identify(emb Embedding) string {
    c.mu.Lock()
    defer c.mu.Unlock()

    bestSpeaker := (*Speaker)(nil)
    bestScore := 0.0

    for _, spk := range c.speakers {
        score := CosineSimilarity(emb, spk.Embedding)
        if score > bestScore {
            bestScore = score
            bestSpeaker = spk
        }
    }

    if bestScore >= c.threshold && bestSpeaker != nil {
        // 匹配到已有说话人，更新 embedding（指数移动平均）
        alpha := c.updateAlpha
        newEmbedding := make(Embedding, len(emb))
        for i := range emb {
            newEmbedding[i] = float32(alpha)*bestSpeaker.Embedding[i] + float32(1-alpha)*emb[i]
        }
        bestSpeaker.Embedding = l2Normalize(newEmbedding)
        bestSpeaker.SegmentCount++
        return bestSpeaker.ID
    }

    // 新说话人，创建
    newID := fmt.Sprintf("S%d", len(c.speakers)+1)
    newSpk := &Speaker{
        ID:        newID,
        Embedding: emb,
        SegmentCount: 1,
        FirstSeen: time.Now(),
    }
    c.speakers = append(c.speakers, newSpk)
    return newID
}

// MergeSimilar 合并相似的说话人（后台定期执行）
// 防止同一说话人被过度分裂
func (c *SpeakerCluster) MergeSimilar() {
    c.mu.Lock()
    defer c.mu.Unlock()

    merged := true
    for merged {
        merged = false
        for i := 0; i < len(c.speakers); i++ {
            for j := i + 1; j < len(c.speakers); j++ {
                score := CosineSimilarity(c.speakers[i].Embedding, c.speakers[j].Embedding)
                if score > c.threshold*1.1 { // 合并阈值略高于识别阈值
                    // 合并 j 到 i
                    total := c.speakers[i].SegmentCount + c.speakers[j].SegmentCount
                    wI := float32(c.speakers[i].SegmentCount) / float32(total)
                    wJ := float32(c.speakers[j].SegmentCount) / float32(total)
                    mergedEmb := make(Embedding, len(c.speakers[i].Embedding))
                    for k := range mergedEmb {
                        mergedEmb[k] = wI*c.speakers[i].Embedding[k] + wJ*c.speakers[j].Embedding[k]
                    }
                    c.speakers[i].Embedding = l2Normalize(mergedEmb)
                    c.speakers[i].SegmentCount = total
                    // 移除 j
                    c.speakers = append(c.speakers[:j], c.speakers[j+1:]...)
                    merged = true
                    break
                }
            }
            if merged {
                break
            }
        }
    }
}
```

### 10.6 调参建议


| 参数              | 推荐范围            | 说明                            |
| --------------- | --------------- | ----------------------------- |
| threshold       | 0.75 ~ 0.85     | 过高会分裂（同一人多个标签），过低会合并（不同人同一标签） |
| updateAlpha     | 0.6 ~ 0.8       | 控制 embedding 更新速度，越高越保守       |
| mergeThreshold  | threshold × 1.1 | 合并阈值，定期后台执行                   |
| minSegmentCount | 2               | 过滤噪声段，少于 N 段的说话人不输出           |


### 10.7 集成到处理流程

```
VAD 切段 → ASR 识别 → [并行] 标点恢复 + 说话人 embedding 提取
                              │                        │
                              ▼                        ▼
                        标点结果                 说话人标签
                              │                        │
                              └──────────┬─────────────┘
                                         ▼
                                   Text Aggregator
                                    (合并输出)
```

说话人 embedding 提取与标点恢复**并行执行**，不阻塞主路径。embedding 提取需要单独的 ECAPA-TDNN ONNX 模型，建议使用独立的轻量引擎（不需要完整 ASREngine）。

---

## 11. Pipeline 并发模型

### 11.1 设计思想

利用 Go 的 goroutine + channel 构建流式处理 Pipeline，实现各阶段解耦和并行：

```
audioChan → vadChan → asrChan → punctChan → spkChan → outputChan
```

### 11.2 Pipeline 架构

```go
type Pipeline struct {
    audioCh   chan *AudioFrame    // 音频输入
    vadCh     chan *VADSegment    // VAD 切分结果
    asrCh     chan *ASRResult     // ASR 识别结果
    punctCh   chan *PunctResult   // 标点恢复结果
    spkCh     chan *DiarizeResult // 说话人分离结果
    outputCh  chan *TranscriptSegment // 最终输出

    vadWorker    *VADWorker
    asrWorker    *ASRWorker
    punctWorker  *PunctWorker
    spkWorker    *SpeakerWorker
    aggWorker    *AggregatorWorker
}

type AudioFrame struct {
    Samples    []float32
    Timestamp  int64     // 绝对时间 (ms)
    SampleRate int
}

type TranscriptSegment struct {
    Speaker   string    // "S1", "S2"...
    Text      string
    StartMs   int64
    EndMs     int64
    Confidence float64
    UTTID     int32
}
```

### 11.3 Worker 实现

```go
// VADWorker 从 audioCh 读取音频帧，输出语音段到 vadCh
type VADWorker struct {
    vad      *StreamingVAD
    buffer   *RingBuffer
}

func (w *VADWorker) Run(ctx context.Context, audioCh <-chan *AudioFrame, vadCh chan<- *VADSegment) {
    for frame := range audioCh {
        w.buffer.Write(frame.Samples)
        event := w.vad.Feed(frame.Samples)

        switch event.Type {
        case VADEndOfUTT:
            seg := w.buffer.ReadFrom(w.currentStart)
            vadCh <- &VADSegment{
                Audio:     seg,
                StartMs:   w.currentStartMs,
                EndMs:     frame.Timestamp,
            }
        }
    }
    close(vadCh)
}

// ASRWorker 从 vadCh 读取语音段，送入引擎识别
func (w *ASRWorker) Run(ctx context.Context, vadCh <-chan *VADSegment, asrCh chan<- *ASRResult) {
    for seg := range vadCh {
        // 临时借引擎 → 推理 → 归还
        result, err := w.executor.RecognizeOnce(ctx, seg.Audio, false)
        if err != nil {
            continue // 非致命，跳过
        }
        asrCh <- &ASRResult{
            Text:     result.Text,
            StartMs:  seg.StartMs,
            EndMs:    seg.EndMs,
        }
    }
    close(asrCh)
}

// PunctWorker 从 asrCh 读取结果，异步加标点
func (w *PunctWorker) Run(ctx context.Context, asrCh <-chan *ASRResult, punctCh chan<- *PunctResult) {
    for result := range asrCh {
        punctText, err := w.executor.AddPunctuationOnce(ctx, result.Text)
        if err != nil {
            punctText = result.Text // 降级：不加标点
        }
        punctCh <- &PunctResult{
            Text:    punctText,
            StartMs: result.StartMs,
            EndMs:   result.EndMs,
        }
    }
    close(punctCh)
}

// SpeakerWorker 从 vadCh (或独立) 读取语音段，提取 embedding 并聚类
func (w *SpeakerWorker) Run(ctx context.Context, vadCh <-chan *VADSegment, spkCh chan<- *DiarizeResult) {
    for seg := range vadCh {
        emb, err := w.extractor.Extract(ctx, seg.Audio)
        if err != nil {
            continue
        }
        speakerID := w.cluster.Identify(emb)
        spkCh <- &DiarizeResult{
            SpeakerID:  speakerID,
            StartMs:    seg.StartMs,
            EndMs:      seg.EndMs,
            Confidence: w.lastScore,
        }
    }
    close(spkCh)
}
```

### 11.4 Pipeline 启动

```go
func NewPipeline(cfg PipelineConfig, pool *EnginePool) *Pipeline {
    p := &Pipeline{
        audioCh:  make(chan *AudioFrame, 100),
        vadCh:    make(chan *VADSegment, 50),
        asrCh:    make(chan *ASRResult, 50),
        punctCh:  make(chan *PunctResult, 50),
        spkCh:    make(chan *DiarizeResult, 50),
        outputCh: make(chan *TranscriptSegment, 50),
    }

    // 启动各 worker goroutine
    go p.vadWorker.Run(ctx, p.audioCh, p.vadCh)
    go p.asrWorker.Run(ctx, p.vadCh, p.asrCh)
    go p.punctWorker.Run(ctx, p.asrCh, p.punctCh)
    go p.spkWorker.Run(ctx, p.vadCh, p.spkCh)  // 并行：从 vadCh 直接读
    go p.aggWorker.Run(ctx, p.punctCh, p.spkCh, p.outputCh)  // 合并标点+说话人

    return p
}

// AggregatorWorker 合并标点结果和说话人结果
func (w *AggregatorWorker) Run(ctx context.Context,
    punctCh <-chan *PunctResult,
    spkCh   <-chan *DiarizeResult,
    outCh   chan<- *TranscriptSegment) {

    // 使用 sync.Map 或 map 按时间范围匹配标点和说话人
    pending := make(map[int64]*PunctResult) // key = StartMs

    for {
        select {
        case p, ok := <-punctCh:
            if !ok { return }
            pending[p.StartMs] = p
        case s, ok := <-spkCh:
            if !ok { return }
            if p, exists := pending[s.StartMs]; exists {
                outCh <- &TranscriptSegment{
                    Speaker:   s.SpeakerID,
                    Text:      p.Text,
                    StartMs:   p.StartMs,
                    EndMs:     p.EndMs,
                    Confidence: s.Confidence,
                }
                delete(pending, s.StartMs)
            }
        }
    }
}
```

### 11.5 实时 vs 离线 Pipeline 差异


| 特性   | 实时 Pipeline                                   | 离线 Pipeline        |
| ---- | --------------------------------------------- | ------------------ |
| 音频输入 | channel 流式写入                                  | 一次性加载全部            |
| VAD  | StreamingVAD 增量检测（FSMN ONNX / onnxruntime_go） | 全量 VAD 分段（同源模型）    |
| ASR  | 逐句识别（低延迟）                                     | 逐段识别（高吞吐）          |
| 说话人  | 在线聚类（增量）                                      | 在线聚类（批量后也可做全局优化）   |
| 标点   | 异步补齐                                          | 可以等全部识别完再批量处理      |
| 输出   | 逐句推送                                          | 一次性返回完整 Transcript |


---

## 12. 分句策略

### 12.1 分句信号来源

分句基于三种信号综合判定：


| 信号       | 强度      | 说明                       |
| -------- | ------- | ------------------------ |
| VAD 静音断句 | ⭐⭐⭐ 强分句 | VAD 检测到连续静音超过阈值（如 500ms） |
| 标点断句     | ⭐⭐ 弱分句  | 检测到句末标点（。！？\n）           |
| ASR 置信度  | ⭐ 辅助    | 单句置信度骤降，可能暗示断句           |


### 12.2 分句算法

```go
type SentenceSplitter struct {
    vad            *StreamingVAD
    punctuation    *Punctuator
    silenceBuf     []float32  // VAD 静音期间的缓冲
    silenceLen     int        // 当前静音长度（样本数）
    vadEndThreshold int        // VAD 静音断句阈值（样本数），500ms @16kHz = 8000
}

// Split 综合三种信号判定是否分句
func (s *SentenceSplitter) ShouldSplit(uttText string, vadEvent VadEvent) bool {
    // 信号 1: VAD 静音断句（强）
    if vadEvent.Type == VADEndOfUTT {
        return true
    }

    // 信号 2: 标点断句（弱）— 仅在 VAD 检测到语音结束后生效
    if vadEvent.Type == VADSilence && s.silenceLen > s.minSilenceForPunc {
        if hasSentenceEndPunctuation(uttText) {
            return true
        }
    }

    return false
}

func hasSentenceEndPunctuation(text string) bool {
    endPuncs := []string{"。", "！", "？", ".", "!", "?", "\n"}
    if len(text) == 0 {
        return false
    }
    last := text[len(text)-1:]
    for _, p := range endPuncs {
        if last == p {
            return true
        }
    }
    return false
}
```

### 12.3 分句优先级规则

```
1. VAD 静音 > 500ms         → 强制分句（无论如何都分）
2. 标点 = [。！？] + VAD静音  → 分句
3. 标点 = [，；：]           → 不分句（等待更多内容）
4. ASR 置信度 < 0.3         → 标记为低置信度段，日志告警
```

### 12.4 分句与说话人的交互

```
VAD 段1 → ASR "今天天气真好" → 标点 "今天天气真好，" → 说话人 S1
VAD 段2 → ASR "你说呢"       → 标点 "你说呢。"       → 说话人 S1
                                                      → 合并为一句话（同一说话人 + 短间隔）
VAD 段3 → ASR "我觉得不错"    → 标点 "我觉得不错。"   → 说话人 S2
                                                      → 新段落（换说话人）
```

**规则**：同一说话人的短间隔 VAD 段（< 300ms）可以合并为同一句话；不同说话人必须分句。

---

## 13. 与 FunASR 能力对齐

### 13.1 能力对照表


| FunASR 能力                 | 本方案实现 | 技术选型                                                                                     |
| ------------------------- | ----- | ---------------------------------------------------------------------------------------- |
| Paraformer ASR            | ✅     | onnxruntime_go + ONNX Runtime + Paraformer                                               |
| FSMN-VAD                  | ✅     | onnxruntime_go + FSMN-VAD；**流式**见 §4.6；Silero 仅作**可选备用**实现，与 §1.4「离线/实时共用 FSMN」并存时需文档化分支 |
| CT-Punc 标点恢复              | ✅     | onnxruntime_go + ONNX Runtime + CT-Punc                                                  |
| 离线 N-gram LM 纠错（wesp-fst） | ❌ 未集成 | 上游 C++ 可选；本仓库贪心 ASR（§1.6）                                                                |
| ITN（fst_itn_zh）           | ❌ 未集成 | 上游 C++ 可选；本仓库无标点后 ITN（§1.6）                                                              |
| CAM++ 说话人分离               | ✅     | onnxruntime_go + ONNX Runtime + ECAPA-TDNN + Go 在线聚类                                     |
| 热词增强                      | ✅     | Trie + score boosting；**接口**（§6.1/§6.2）与 **文件**合并（§4.9）                                  |
| 长语音识别                     | ✅     | VAD 切段 + 分段推理                                                                            |
| 实时流式识别                    | ✅     | WebSocket + Streaming Pipeline                                                           |
| 多语言                       | 🔜 预留 | 多模型加载 + 语言检测                                                                             |
| 语音端点检测                    | ✅     | StreamingVAD（FSMN VAD + onnxruntime_go，§4.6）                                             |


### 13.2 模型清单


| 模块      | 模型            | 推荐来源               | ONNX 大小 |
| ------- | ------------- | ------------------ | ------- |
| ASR     | paraformer-zh | ModelScope/FunASR  | ~220MB  |
| VAD     | fsmn-vad      | ModelScope/FunASR  | ~2MB    |
| VAD (备) | silero-vad    | PyTorch Hub → ONNX | ~2MB    |
| 标点      | ct-punc-c     | ModelScope/FunASR  | ~110MB  |
| 说话人     | ecapa-tdnn    | SpeechBrain → ONNX | ~80MB   |


### 13.3 推理方式对比


| 方式                                  | 延迟  | 部署复杂度       | 精度  | 推荐场景       |
| ----------------------------------- | --- | ----------- | --- | ---------- |
| onnxruntime_go + ONNX Runtime (本方案) | 低   | Go 服务 + 动态库 | 高   | 生产部署       |
| Python gRPC 服务                      | 中   | 需 Python 环境 | 最高  | 快速实验/模型验证  |
| TensorRT                            | 最低  | 需 GPU + 编译  | 高   | 高吞吐 GPU 部署 |


### 13.4 JSON 输出格式（标准）

**对外（离线，《音频文件识别》）**：轮询 `asrResult` 成功时，**顶层**含 `**message`、`result`（字符串 `"0"`）、`status`（如 `"200"`）**；`**data` 为数组**，元素为 **AsrText**（`sentence_id`、`status_code`、`begin_time`、`end_time`（毫秒）、`text`、`timespan`、`vprName` 等，§6.1.3）。**失败**时 `**result` 为 `"-1"`** 或 `message` 非空，无有效 `data`。

```json
{
  "message": "",
  "result": "0",
  "status": "200",
  "data": [
    {
      "sentence_id": 1,
      "status_code": 0,
      "begin_time": 0,
      "end_time": 12345,
      "text": "今天天气真好，我们去吃饭吧。",
      "timespan": 1730000000000
    },
    {
      "sentence_id": 2,
      "status_code": 0,
      "begin_time": 12800,
      "end_time": 18000,
      "text": "好的，我也觉得不错。",
      "vprName": "说话人2"
    }
  ]
}
```

**实时（WebSocket，《实时流音频识别》）**：下行每条片段 `**code`** 为 `**2300**`（结果）或 `**2301**`（失败），字段见 §6.2.5（`msg`、`name`、`sentence_id`、`status_code`、`begin_time`、`end_time`、`text`、`timespan` 等）。

**内部聚合**（若网关再包装为 `code`/`message` envelope）：可与历史 `segments` + `start_ms` 形状兼容，但**不应**与对外 **§6.1** 路径混用同一文档而不加说明。

### 13.5 与 FunASR `runtime/onnxruntime`（C++）行为对齐

参考上游仓库 `**modelscope/FunASR`** 下 `**runtime/onnxruntime/**`（入口示例 `bin/funasr-onnx-offline.cpp`，核心 API 实现在 `**src/funasrruntime.cpp**` 等）。**语音引擎落地时**（初始化参数、`model_path` 键、句柄生命周期、在线/离线 API 对应关系）按 **§4.2「与 FunASR runtime/onnxruntime（C++）实现映射」** 逐项实现；**算法与数据流实现可借鉴 C++ 源码**见 **§4.0**。本节为**语义与流水线顺序**对照，便于联调与排错。


| 主题           | FunASR C++（典型离线 `FunOfflineInfer`）                                                                                         | 本设计                                              |
| ------------ | -------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| **音频**       | 非 wav/pcm 走 **FFmpeg**（`FfmpegLoad`）                                                                                       | §4.3 `AudioProcessor` + FFmpeg，一致                |
| **VAD**      | `UseVad()` 时 `audio.CutSplit`                                                                                              | §1.4 / §4.6 FSMN VAD，一致                          |
| **ASR + LM** | `asr_handle->Forward(..., hw_emb, dec_handle)`，**WFST 解码器在 `Forward` 内**；`dec_handle` 来自 `FunASRWfstDecoderInit`（`lm_dir`） | **本仓库**：无 `dec_handle`/WFST，**CTC 贪心** ASR（§1.6） |
| **标点**       | `UsePunc()` 时 `punc_handle->AddPunc(p_result->msg)`；若启用 ITN 则在 ITN **之前**                                                  | CT-Punc ONNX（§1.5）；标点后即分句聚合                      |
| **ITN**      | `UseITN() && itn` 时 `itn_handle->Normalize(p_result->msg)`；**在 `AddPunc` 之后**                                              | **本仓库不调用**                                       |
| **热词**       | `CompileHotwordEmbedding` + `FunWfstDecoderLoadHwsRes` 等与解码器联动                                                             | §4.9 Trie + 接口合并；**无** WFST 热词图增量                |


**结论**：上游典型全链路为 **ASR（可选解码期 LM）→ 标点 →（可选）ITN**。**本仓库**实现 **ASR（贪心）→ 标点**，省略 LM/ITN；数字与书面形式等需自行后处理或对接外部 ITN。

### 13.6 一句话总结

> 用 VAD 切分 → 用 **贪心** ASR 识别 → 用标点 + 说话人做结构化 → **无** 进程内 ITN；用 Go Pipeline 做实时化（与上游全链路差异见 §1.6）

