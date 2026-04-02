# 阶段 5 实施计划：WebSocket 与流式 Paraformer（MVP）

> 对应：[implementation-phases.md §9](./implementation-phases.md) 与 **§6.2**

## 目标

`GET /asr/api/v1/stream` 可连接；首条 JSON **`type:1100`** 鉴权应答 **`code:2100/2101`**；二进制 PCM；结果 JSON **`code:2300/2301`**（§6.2.5 最小字段：`msg`, `text`, `sentence_id`, `status_code`, `begin_time`, `end_time`）。

## 交付物（MVP）

| 组件 | 说明 |
|------|------|
| `internal/stream/ws.go` | `github.com/coder/websocket`；读文本首帧 + 二进制循环 |
| `internal/stream/ring.go` | 定长字节环形缓冲（配置 `stream.chunk_size`） |
| `internal/stream/session.go` | 缓冲到一定样本后调用 **离线引擎** 一次性识别并 **`code:2301` final**（占位流式；日志标明 `streaming=mvp_offline_chunk`） |
| 注释 | 标明与 §4.2 encoder+decoder 全量流式的差距，便于阶段 5 后续迭代 |

## 依赖

阶段 1 引擎；可与阶段 4 并行，但全量流式需替换为 `paraformer_online` 双 Session。

## 验收

浏览器/脚本连上 WS，发送若干 PCM 二进制帧，收到至少一条 `2300/2301` JSON。
