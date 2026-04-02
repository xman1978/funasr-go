package vad

import "fmt"

// extractVADProbFrames 将 ONNX 首路输出的 [1,?,?] float 张量还原为逐帧 logit（每帧 len=类别数）。
//
// FunASR 官方 C++（runtime/onnxruntime/src/fsmn-vad.cpp Forward）假定 layout 为
// [batch, num_frames, feature_dim]，即 [1,T,C]。部分第三方导出可能为 [1,C,T]，此处对二者做启发式兼容。
func extractVADProbFrames(data []float32, shp []int64, featT int) (probs [][]float32, layout string, err error) {
	if len(shp) != 3 || shp[0] != 1 {
		return nil, "", fmt.Errorf("vad prob bad shape %v", shp)
	}
	d1, d2 := int(shp[1]), int(shp[2])
	if d1 <= 0 || d2 <= 0 {
		return nil, "", fmt.Errorf("vad prob non-positive dim %v", shp)
	}

	tryTC := func(tOut, dim int) [][]float32 {
		if tOut > featT {
			tOut = featT
		}
		if tOut <= 0 || dim <= 0 || len(data) < tOut*dim {
			return nil
		}
		out := make([][]float32, tOut)
		for i := 0; i < tOut; i++ {
			base := i * dim
			row := make([]float32, dim)
			copy(row, data[base:base+dim])
			out[i] = row
		}
		return out
	}
	// [1,C,T] contiguous: index(c,t) = c*T + t
	tryCT := func(dim, tOut int) [][]float32 {
		if tOut > featT {
			tOut = featT
		}
		if tOut <= 0 || dim <= 0 || len(data) < dim*tOut {
			return nil
		}
		out := make([][]float32, tOut)
		for t := 0; t < tOut; t++ {
			row := make([]float32, dim)
			for c := 0; c < dim; c++ {
				row[c] = data[c*tOut+t]
			}
			out[t] = row
		}
		return out
	}

	// [1,T,C]：C 可为 2（二分类导出）或数百（FSMN monophone，如 config encoder_conf.output_dim=248）。
	if d1 == featT && d2 >= 1 {
		if p := tryTC(d1, d2); p != nil {
			return p, "TC", nil
		}
	}
	if d2 == featT && d1 >= 1 {
		if p := tryCT(d1, d2); p != nil {
			return p, "CT", nil
		}
	}
	// 启发式：小维为类别数、大维为时间步（2 类常见误排成 [1,2,T]）
	const smallClass = 32
	if d1 <= smallClass && d2 > max(8, d1*8) {
		if p := tryCT(d1, d2); p != nil {
			return p, "CT", nil
		}
	}
	if d2 <= smallClass && d1 > max(8, d2*8) {
		if p := tryTC(d1, d2); p != nil {
			return p, "TC", nil
		}
	}
	return nil, "", fmt.Errorf("vad prob shape %v vs feat_T=%d", shp, featT)
}
