# 阶段 1 实施计划：离线 ASR 内核

> 对应：[implementation-phases.md §5](./implementation-phases.md)  
> 日期：2026-03-30

## 目标

单线程能从 **16 kHz 单声道 PCM（float32）** 跑通 **离线 Paraformer** 得到中文文本（无 VAD / 标点）。

## 技术对齐（FunASR C++ `paraformer.cpp`）

| 环节 | 说明 |
|------|------|
| 波形进 Fbank | 样本 × **32768** 再入类 Kaldi Fbank（设计 §4.4；与 `FbankKaldi` 一致） |
| LFR + CMVN | `LfrCmvn`：首部镜像填充 `(lfr_m-1)/2` 帧、`T_lrf=ceil(T/lfr_n)`、窗内拼 `lfr_m` 帧；**CMVN** `(x+mean)*inv_std` |
| ONNX | 动态轴；`GetInputOutputInfo` 解析输入/输出名与类型；`speech_lengths` 按模型实际类型（int32/int64） |
| 解码 | CTC 贪心：blank 去重；词表来自 `tokens.json` |

## 交付物

| 包/类型 | 职责 |
|---------|------|
| `internal/engine.Pool` | `Warmup` / `Get` / `Put` / `Close`、`MaxSize()` |
| `internal/engine.ASREngine` | 加载 ONNX + CMVN + LFR 参数 + tokens；`RecognizePCM` |
| `internal/feature` | Fbank（纯 Go + `go-dsp` FFT）、LFR+CMVN、YAML 读 `lfr_m`/`lfr_n` |
| `internal/feature` | 解析 `am.mvn`（Nnet AddShift / Rescale） |

## 依赖

阶段 0；本机 ONNX Runtime 动态库与 `onnxruntime_go` 版本匹配。

## 验收

- `go test ./internal/engine/...`：短静音/短音频推理不 panic，文本可为空但不崩溃
- 日志可见：池预热、单次推理帧数、首段解码耗时

## 风险

- 纯 Go Fbank 与 Kaldi 数值存在细微差，必要时再换 CGO Kaldi（设计 §4.4）。
