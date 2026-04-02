# 阶段 3 实施计划：离线后处理（标点）

> 对应：[implementation-phases.md §7](./implementation-phases.md)  
> 顺序：**ASR → 标点**（本仓库不集成上游的 N-gram WFST/LM 与 ITN，见 [asr-design.md §1.6](./asr-design.md)）

## 目标

离线结果经 **CT-Punc ONNX**（若可用）输出**带标点文本**；不在此阶段接入 `fst_itn_zh`、`speech_ngram_lm_zh-cn-ai-wesp-fst` 或 Vellum 类资源。

## 交付物

| 组件 | 说明 |
|------|------|
| `internal/engine` / `internal/text.PuncRestorer` | 加载 `model.punc`；文本 → CT-Punc ONNX → 带标点文本 |
| `internal/pipeline.TextAggregator`（或管线内等价逻辑） | 多段 `sentence_id` / 时间戳字段最小填充 |

## 依赖

阶段 2。

## 验收

- 离线管线在标点后直接分句聚合；日志/SDK 行为与当前 `Offline` 实现一致。
- 若需与 FunASR C++ **完整**链路的 WFST/ITN，参见 `asr-design.md` **§13.5**（上游对照），不在本阶段交付。
