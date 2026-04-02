package vad

// Segment 语音时间段（毫秒），相对整段 PCM 起点。
type Segment struct {
	StartMS int
	EndMS   int
}

// WholeUtterance 未启用 VAD 或失败时的回退：整段视为一条语音。
func WholeUtterance(pcmLenSamples, sampleRate int) []Segment {
	if sampleRate <= 0 {
		sampleRate = 16000
	}
	durMS := pcmLenSamples * 1000 / sampleRate
	return []Segment{{StartMS: 0, EndMS: durMS}}
}

// SegmentByMaxDurationMS 将 [0,totalMS) 按最长 maxSegMS 切成连续区间（用于 VAD 概率为空时的回退）。
func SegmentByMaxDurationMS(totalMS, maxSegMS int) []Segment {
	if totalMS <= 0 || maxSegMS <= 0 {
		return nil
	}
	var out []Segment
	for start := 0; start < totalMS; start += maxSegMS {
		end := start + maxSegMS
		if end > totalMS {
			end = totalMS
		}
		out = append(out, Segment{StartMS: start, EndMS: end})
	}
	return out
}

// SlicePCM 按毫秒边界切 float32 PCM（16kHz）。
func SlicePCM(pcm []float32, sampleRate int, seg Segment) []float32 {
	if sampleRate <= 0 {
		sampleRate = 16000
	}
	a := seg.StartMS * sampleRate / 1000
	b := seg.EndMS * sampleRate / 1000
	if a < 0 {
		a = 0
	}
	if b > len(pcm) {
		b = len(pcm)
	}
	if a >= b {
		return nil
	}
	out := make([]float32, b-a)
	copy(out, pcm[a:b])
	return out
}
