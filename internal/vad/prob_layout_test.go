package vad

import "testing"

func TestExtractVADProbFramesTC(t *testing.T) {
	const T, C = 500, 2
	data := make([]float32, T*C)
	for i := 0; i < T; i++ {
		data[i*C+0] = 0
		data[i*C+1] = 1 // speech
	}
	probs, layout, err := extractVADProbFrames(data, []int64{1, T, C}, T)
	if err != nil {
		t.Fatal(err)
	}
	if layout != "TC" || len(probs) != T {
		t.Fatalf("got layout=%s n=%d", layout, len(probs))
	}
	if probs[T-1][1] != 1 {
		t.Fatalf("bad last row")
	}
}

func TestExtractVADProbFramesCT(t *testing.T) {
	const C, T = 2, 500
	data := make([]float32, C*T)
	for t := 0; t < T; t++ {
		data[0*T+t] = 0
		data[1*T+t] = 1
	}
	probs, layout, err := extractVADProbFrames(data, []int64{1, C, T}, T)
	if err != nil {
		t.Fatal(err)
	}
	if layout != "CT" || len(probs) != T {
		t.Fatalf("got layout=%s n=%d", layout, len(probs))
	}
	if probs[T-1][1] != 1 {
		t.Fatalf("bad last row")
	}
}

// 与 ModelScope speech_fsmn_vad_zh-cn-16k-common-onnx 一致：首路 [1,T,248] monophone。
func TestExtractVADProbFramesTC248(t *testing.T) {
	const T, C = 100, 248
	data := make([]float32, T*C)
	probs, layout, err := extractVADProbFrames(data, []int64{1, T, C}, T)
	if err != nil {
		t.Fatal(err)
	}
	if layout != "TC" || len(probs) != T || len(probs[0]) != C {
		t.Fatalf("got layout=%s frames=%d row=%d", layout, len(probs), len(probs[0]))
	}
}

func TestExtractVADProbFramesCTHeuristic(t *testing.T) {
	const C, T = 2, 1000
	data := make([]float32, C*T)
	for t := 0; t < T; t++ {
		data[0*T+t] = -1
		data[1*T+t] = 1
	}
	// featT 与 ONNX 时间维差 1 时仍应走 CT 启发式
	featT := T - 1
	probs, layout, err := extractVADProbFrames(data, []int64{1, C, T}, featT)
	if err != nil {
		t.Fatal(err)
	}
	if layout != "CT" || len(probs) != featT {
		t.Fatalf("got layout=%s n=%d want %d", layout, len(probs), featT)
	}
}

func TestSegmentByMaxDurationMS(t *testing.T) {
	segs := SegmentByMaxDurationMS(65000, 20000)
	if len(segs) != 4 {
		t.Fatalf("got %d segs: %v", len(segs), segs)
	}
	if segs[3].EndMS-segs[3].StartMS != 5000 {
		t.Fatalf("last chunk: %v", segs[3])
	}
}
