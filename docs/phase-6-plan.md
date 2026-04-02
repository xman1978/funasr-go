# 阶段 6 实施计划：双队列与生产特性（骨架）

> 对应：[implementation-phases.md §10](./implementation-phases.md)

## 目标

抽象 **实时高优先 / 离线低优先** 调度接口；引擎池 **`PutWithCheck` 占位**（记录 TODO §4.1）；**Prometheus** `/metrics` 可注册（无依赖时计数器用 `expvar` 或简单 `atomic`）。

## 交付物

| 项 | 说明 |
|----|------|
| `internal/dispatcher.Dispatcher` | `RealtimeSubmit` / `OfflineSubmit`；离线深度限制；超时 context |
| `internal/hotwords.Manager` | 读 `hotwords.file`；与请求体 `hotwords` 合并（限额）；**当前仅记录日志+截断** |
| `internal/metrics.Metrics` | `RegisterHTTP` 挂到 mux；`offline_queue_depth`, `recognize_ms` 等 |
| `EnginePool.PutWithCheck` | 占位：等同 `Put` 并 Debug 日志 |

## 依赖

阶段 4 + 5。

## 验收

并发上传时 `metrics` 可观测；接口齐全，坏死剔除留 TODO。
