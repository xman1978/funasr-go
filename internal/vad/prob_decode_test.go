package vad

import "testing"

func TestProbsToSegments(t *testing.T) {
	y := &YAMLRoot{}
	y.ModelConf.FrameInMS = 10
	y.ModelConf.MaxEndSilenceTime = 50
	y.ModelConf.MaxSingleSegment = 500
	y.ModelConf.SpeechNoiseThres = 0.5
	y.ModelConf.SilToSpeechThres = 30
	y.ModelConf.SpeechToSilThres = 30
	// 2s silence + 1s speech + silence
	var probs [][]float32
	for i := 0; i < 200; i++ {
		probs = append(probs, []float32{0, -2}) // silence
	}
	for i := 0; i < 100; i++ {
		probs = append(probs, []float32{-2, 0}) // speech
	}
	for i := 0; i < 200; i++ {
		probs = append(probs, []float32{0, -2})
	}
	segs := probsToSegments(probs, y)
	if len(segs) < 1 {
		t.Fatalf("expected segments, got %v", segs)
	}
}

// 连续语音超过 max_single_segment_time 时必须拆成多段，且不得因 gap=0 再并回一条。
func TestProbsToSegmentsForcedMaxLenDoesNotCollapse(t *testing.T) {
	y := &YAMLRoot{}
	y.ModelConf.FrameInMS = 10
	y.ModelConf.MaxEndSilenceTime = 800
	y.ModelConf.MaxSingleSegment = 500 // 500ms → 每 50 帧一切
	y.ModelConf.SpeechNoiseThres = 0.5
	y.ModelConf.SilToSpeechThres = 30
	y.ModelConf.SpeechToSilThres = 30
	const nFrames = 150
	probs := make([][]float32, nFrames)
	for i := range probs {
		probs[i] = []float32{-2, 0} // speech
	}
	segs := probsToSegments(probs, y)
	if len(segs) < 3 {
		t.Fatalf("expected >=3 segments from forced max segment split, got %d: %v", len(segs), segs)
	}
}
