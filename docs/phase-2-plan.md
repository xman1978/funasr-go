# 阶段 2 实施计划：音频管线与 VAD

> 对应：[implementation-phases.md §6](./implementation-phases.md)

## 目标

从文件/字节到 16 kHz mono float32 PCM，经 **FSMN-VAD**（若推理可用）分段后逐段调用阶段 1 `RecognizePCM`，拼接文本。

## 交付物

| 组件 | 说明 |
|------|------|
| `internal/audio.Processor` | WAV(PCM/int16/float) 解码、时长/大小校验、可选 FFmpeg 转 PCM（`audio.ffmpeg`） |
| `internal/audio` | 线性重采样到 16 kHz、转单声道 |
| `internal/vad` | 加载 `model.vad` ONNX；按 `vad/config_yaml` 的 `lfr_m=5,lfr_n=1` 构造 **400** 维特征；输出时间段列表 |
| `internal/pipeline.OfflineFileToText` | VAD 切段 → 池借引擎 → 识别 → 拼接（本阶段可无标点） |

## 依赖

阶段 1。

## 验收

- 给定本地 `.wav` 可跑通 `文件 → 文本`（VAD 失败时回退为整段一次识别并打日志）。

## 风险

- VAD 与 ASR 的 CMVN/LFR 不同，必须独立解析 `speech_fsmn_vad` 目录下的 `am.mvn` 与 `config.yaml`。
