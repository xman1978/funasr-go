# 阶段 7 实施计划：增强能力（占位与路由）

> 对应：[implementation-phases.md §11]

## 目标

按设计预留扩展点：**说话人分离 / 解码期 WFST·LM（上游 C++ 有，本仓库未接）/ 测试页 / GPU EP** 均不在本迭代完整实现；提供 **路由与配置开关** 及明确日志说明。

## 交付物

| 项 | 说明 |
|----|------|
| `GET /test` | 当 `server.enable_test_page: true` 时返回简短 HTML（内嵌最小说明 + WS URL 提示） |
| `model.execution_provider` | 启动时 `Info` 记录；CUDA **未接线**时 Warn |
| 代码注释 | §10 ECAPA、§4.2 与上游 C++ 对照、`punc_corrected` 延迟推送等指向 `asr-design.md` |

## 依赖

阶段 6。

## 验收

开启 `enable_test_page` 可访问 `/test`；关闭时 404。
