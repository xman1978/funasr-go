package feature

import "math"

// LfrAndCMVN 对齐 FunASR Paraformer::LfrCmvn：前向镜像填充、按 lfr_n 取窗拼接 lfr_m 帧，再 CMVN。
func LfrAndCMVN(feats [][]float32, lfrM, lfrN int, mean, invStd []float32) [][]float32 {
	if len(feats) == 0 || len(feats[0]) == 0 {
		return nil
	}
	dim := len(feats[0])
	featDim := lfrM * dim
	if len(mean) != featDim || len(invStd) != featDim {
		return nil
	}
	pad := (lfrM - 1) / 2
	padded := make([][]float32, 0, len(feats)+pad)
	for i := 0; i < pad; i++ {
		row := make([]float32, dim)
		copy(row, feats[0])
		padded = append(padded, row)
	}
	padded = append(padded, feats...)
	T := len(padded)
	Tlrf := int(math.Ceil(float64(T) / float64(lfrN)))
	out := make([][]float32, 0, Tlrf)
	for i := 0; i < Tlrf; i++ {
		base := i * lfrN
		if lfrM <= T-base {
			row := make([]float32, 0, featDim)
			for j := 0; j < lfrM; j++ {
				row = appendRow(row, padded[base+j])
			}
			out = append(out, row)
			continue
		}
		row := make([]float32, 0, featDim)
		for j := 0; j < T-base; j++ {
			row = appendRow(row, padded[base+j])
		}
		numPad := lfrM - (T - base)
		last := padded[T-1]
		for j := 0; j < numPad; j++ {
			row = appendRow(row, last)
		}
		out = append(out, row)
	}
	for ti := range out {
		row := out[ti]
		for j := range row {
			row[j] = (row[j] + mean[j]) * invStd[j]
		}
	}
	return out
}

func appendRow(dst []float32, src []float32) []float32 {
	return append(dst, src...)
}
