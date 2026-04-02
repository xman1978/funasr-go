package vad

// probsToSegments 将逐帧 NN 输出（logit，与 FunASR ONNX 一致）转为语音段。
// 实现见 e2e_offline.go，对齐 C++：runtime/onnxruntime/src/e2e-vad.h 中 E2EVadModel + WindowDetector。
func probsToSegments(probs [][]float32, y *YAMLRoot) []Segment {
	return probsToSegmentsFunASR(probs, y)
}
