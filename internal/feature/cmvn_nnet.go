package feature

import (
	"fmt"
	"os"
	"strconv"
	"strings"
)

// ParseAmMVNNNet 解析 FunASR ONNX 目录中 am.mvn（Nnet 格式）：取维数>=128 的两段长向量，
// 依次为 AddShift / Rescale，与 C++ LfrCmvn 一致：归一化 (x + mean) * inv_std。
func ParseAmMVNNNet(path string) (mean, invStd []float32, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read cmvn %s: %w", path, err)
	}
	lines := strings.Split(string(raw), "\n")
	var big [][]float32
	const minCMVNDim = 128
	for _, ln := range lines {
		i := strings.Index(ln, "[")
		j := strings.LastIndex(ln, "]")
		if i < 0 || j <= i {
			continue
		}
		vals, e := parseFloatSlice(ln[i+1 : j])
		if e != nil || len(vals) < minCMVNDim {
			continue
		}
		big = append(big, vals)
	}
	if len(big) < 2 {
		return nil, nil, fmt.Errorf("cmvn %s: need two long bracket vectors (AddShift/Rescale), got %d", path, len(big))
	}
	mean, invStd = big[0], big[1]
	if len(mean) != len(invStd) {
		return nil, nil, fmt.Errorf("cmvn %s: mean dim %d != inv_std dim %d", path, len(mean), len(invStd))
	}
	return mean, invStd, nil
}

func parseFloatSlice(inner string) ([]float32, error) {
	fields := strings.Fields(inner)
	out := make([]float32, 0, len(fields))
	for _, f := range fields {
		v, err := strconv.ParseFloat(f, 32)
		if err != nil {
			return nil, err
		}
		out = append(out, float32(v))
	}
	return out, nil
}
