# funasr-go

基于 Go 与 [ONNX Runtime](https://onnxruntime.ai/) 的中文语音识别服务：离线文件转写与 WebSocket 实时流式识别，接口与行为对齐仓库内 [`docs/asr-design.md`](docs/asr-design.md) 的设计说明。

## 功能概览

- **离线 ASR**：上传音频或常见视频（抽取音轨）→ 异步任务 → 轮询结果（VAD 切段、标点、可选说话人区分、热词等）
- **实时流式**：`WebSocket` 连续识别（VAD 切段、多段结果推送）
- **可选测试页**：浏览器演示（需在配置中开启）

## 环境要求

| 依赖 | 说明 |
|------|------|
| Go | [`go.mod`](go.mod) 中声明的版本（当前为 1.25+） |
| ONNX Runtime | 与 [`github.com/yalue/onnxruntime_go`](https://github.com/yalue/onnxruntime_go) 所用版本匹配的动态库 |
| FFmpeg（可选） | 离线将 **压缩音频**（mp3、m4a、aac 等）与 **视频容器**（mp4、mov、mkv、webm、avi、flv、wmv、mpeg、ts 等）转为 16 kHz 单声道 PCM 时需本机可用 `ffmpeg`；视频仅抽取**第一条音轨**（见 `config.yml` 中 `audio.ffmpeg` 与 `internal/offline/store.go` 的扩展名推断） |

## 快速开始

### 1. 配置

将 [`config.yml`](config.yml) 放在运行时的当前目录，或通过 **命令行 / 环境变量** 指定路径：

- 启动参数：`-config /path/to/config.yml`
- 环境变量：`ASR_CONFIG` 或 `FUNASR_GO_CONFIG`（与空 `-config` 时等价）

模型文件路径在 `config.yml` 的 `model.*` 下配置，默认相对 **配置文件所在目录** 解析。

### 2. ONNX Runtime 动态库

在调用推理前需要能被 [`onnxruntime_go`](https://github.com/yalue/onnxruntime_go) 加载。推荐任选其一：

1. **环境变量（优先）**  
   - `FUNASR_ONNX_LIB`：直接设为 `.dll` / `.so` / `.dylib` 的完整路径  
   - 或 `ONNXRUNTIME_SHARED_LIBRARY_PATH`：同上  

2. **随程序打包**  
   在工作目录或可执行文件目录下放置目录 `onnxruntime/`，并放入对应平台文件名，例如：  
   - Windows：`onnxruntime-win-x64.dll`  
   - Linux x64：`onnxruntime-linux-x64.so`  
   - Linux aarch64：`onnxruntime-linux-aarch64.so`  
   - macOS ARM64：`libonnxruntime-macos-arm64.dylib`  

3. **系统路径**  
   将官方发布的 ONNX Runtime 解压目录加入 `PATH`（或按该库文档设置 `ORT_DYLIB_PATH` 等），确保能解析到动态库。

若初始化失败，日志会提示检查 `PATH` / `ORT_DYLIB_PATH` 等。

### 3. 运行

在项目根目录执行（保证 `page/` 下 HTML 可被默认静态页路由加载）：

```bash
go run .
```

指定页面资源根目录（内含 `page/*.html`）：

```bash
go run . -page .
```

编译：

```bash
go build -o asr-server .
```

## HTTP 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/health` | 健康检查 |
| `POST` | `/asr/api/v1/file/upload` | 上传音频或视频文件（文件名须带服务端识别的扩展名），返回 `audioId` |
| `POST` | `/asr/api/v1/file/startAsr` | 根据 `audioId` 启动转写任务 |
| `POST` | `/asr/api/v1/file/asrResult` | 按 `taskId` 轮询单任务结果 |
| `POST` | `/asr/api/v1/file/asrResults` | 批量查询任务结果 |
| `GET` | `/asr/api/v1/stream` | WebSocket 实时识别（见 `docs/asr-design.md` 第 6.2 节） |
| `GET` | `/metrics` | 指标（需 `metrics.enabled: true`，与主服务同端口） |

测试页（需 `server.enable_test_page: true`）：

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/online` | 实时转写演示 → [`page/online-transcribe.html`](page/online-transcribe.html) |
| `GET` | `/offline` | 离线上传演示 → [`page/offline-transcribe.html`](page/offline-transcribe.html) |

## 模型与资源

- 默认模型路径约定见根目录 [`config.yml`](config.yml)（如 Paraformer 离线/在线、VAD、标点、说话人等 ONNX 与配套 `tokens`、`cmvn`、`config.yaml`）。
- 热词等辅助文件见配置中 `hotwords`、`configs/` 等路径。

更完整的阶段说明与接口约定见 [`docs/implementation-phases.md`](docs/implementation-phases.md) 与 [`docs/asr-design.md`](docs/asr-design.md)。

## 项目结构（简要）

```
.
├── main.go              # 服务入口
├── config.yml           # 默认配置示例
├── internal/            # HTTP/WebSocket、引擎、流水线、VAD、文本后处理等
├── page/                # 浏览器测试页
├── configs/             # 如热词列表等
└── docs/                # 设计与实现说明
```

## 许可证

若仓库根目录包含 `LICENSE` 文件，以该文件为准；否则以项目维护者声明为准。
