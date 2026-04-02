# 阶段 0 实施计划：工程与配置骨架

> 对应：[implementation-phases.md §4](./implementation-phases.md)  
> 日期：2026-03-30

## 目标

进程可启动、配置可读、日志可用、健康检查与模型路径校验到位；**不进行完整 ASR 推理**。

## 交付物

| 项 | 说明 |
|----|------|
| 目录布局 | `cmd/asr-server/main.go`、`internal/config`、`internal/logging`、`internal/server`、`internal/app`（或等价组合） |
| `go.mod` / `go.sum` | Go 1.22+，依赖 `gopkg.in/yaml.v3`，预留 `onnxruntime_go` |
| 根目录 `config.yml` | 字段对齐 `asr-design.md` §7；模型路径与仓库内 `model_quant.onnx` 等实际文件名一致 |
| 配置加载 | 默认 `./config.yml`，`-config` 标志、`ASR_CONFIG` / `FUNASR_GO_CONFIG` 环境变量覆盖 |
| ONNX Runtime | `InitializeEnvironment()`；`ORT_DYLIB_PATH`（Windows）等环境变量在 README 说明 |
| `GET /health` | 返回 JSON：`ok`、`version`、可选配置摘要 |
| 模型校验 | 启动或 `/health` 时检查关键路径存在；缺失时明确日志与 HTTP 提示 |
| Panic 恢复 | HTTP 中间件 `recover` + 日志 |

## 依赖

无前置阶段。

## 验收

- `go build ./...` 通过
- 启动后 `GET /health` 200
- 故意损坏配置或删除模型路径时错误信息可读

## 风险

- Windows 下需用户自行安装与 `onnxruntime_go` 版本匹配的 `onnxruntime.dll`（阶段 1 正式跑推理时必需）。
