# 阶段 4 实施计划：离线 HTTP API（§6.1）

> 对应：[implementation-phases.md §8](./implementation-phases.md) 与 asr-design **§6.1**

## 目标

实现 `upload` → `startAsr` → `asrResult`（可选 `asrResults`）；信封字段 **`message` / `result` / `status`**；**不向客户端返回服务器临时文件绝对路径**；`audioId`/`taskId` 使用不透明 id（UUID）。

## 交付物

| 路径 | 行为 |
|------|------|
| `POST /asr/api/v1/file/upload` | multipart `file` → 存临时目录 → 返回 `result`=audioId |
| `POST .../startAsr` | JSON `audioId` + 可选 `hotwords` → 入队离线任务 → `result`=taskId |
| `POST .../asrResult` | JSON `taskId` → `result` 为 `"0"|"1"|"-1"` 等，`data` 为 AsrText 列表 |
| `POST .../asrResults` | 批量 `taskIds` → `data` 为 TaskRes 列表 |
| `internal/offline.Store` | 内存 map + 互斥锁（MVP）；任务状态机：排队/运行/完成/失败 |
| `internal/server/dispatcher`（初版） | 单 goroutine 消费离线任务，调用 pipeline |

## 依赖

阶段 3。

## 验收

curl 跑通一轮；失败时 `result="-1"` 且 `message` 非空。
