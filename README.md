# funasr-go

依据 `docs/implementation-phases.md` 分阶段实现的中文离线/流式 ASR 服务（Go 1.22+）。

## 运行

1. 将 `config.yml` 置于项目根目录（或通过 `-config` / 环境变量 `ASR_CONFIG`、`FUNASR_GO_CONFIG` 指定）。
2. 安装与 **github.com/yalue/onnxruntime_go** 版本匹配的 [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) 动态库；Windows 可将目录加入 `PATH` 或设置 `ORT_DYLIB_PATH` 指向含 `onnxruntime.dll` 的目录。
3. 在项目根目录执行 `go run ./cmd/asr-server/`（使 `page/` 下 HTML 可被 `/online`、`/offline` 加载），或通过 `-page <根目录>` 指定路径。

## 接口（进行中）

- `GET /health` — 健康检查  
- `POST /asr/api/v1/file/upload` — 离线上传（§6.1.1）  
- `POST /asr/api/v1/file/startAsr` — 建任务（§6.1.2）  
- `POST /asr/api/v1/file/asrResult` — 轮询（§6.1.3）  
- `GET /asr/api/v1/stream` — WebSocket 实时（§6.2，MVP 缓冲后离线识别）  
- `GET /online` — 实时转录页 → [`page/online-transcribe.html`](page/online-transcribe.html)
- `GET /offline` — 离线上传 + 转录 + 播放器样式结果 → [`page/offline-transcribe.html`](page/offline-transcribe.html)（需 `server.enable_test_page: true`）

## 模型目录

模型放于 `models/`（见根目录 `config.yml` 中路径；当前仓库示例使用 `model_quant.onnx` / `decoder_quant.onnx`）。
