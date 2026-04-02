package feature

import "math"

// hzToMel HTK 风格 mel 刻度，与 Kaldi/FunASR 常用定义一致。
func hzToMel(hz float64) float64 {
	return 1127.0 * math.Log(1.0+hz/700.0)
}

func melToHz(mel float64) float64 {
	return 700.0 * (math.Exp(mel/1127.0) - 1.0)
}

// buildMelFilterbank 返回形状 [nMels][nFreq] 的三角滤波器（行归一化），nFreq = fftSize/2+1。
func buildMelFilterbank(sr, nMels, fftSize int, fMin, fMax float64) [][]float64 {
	nFreq := fftSize/2 + 1
	bank := make([][]float64, nMels)
	for i := range bank {
		bank[i] = make([]float64, nFreq)
	}
	if fMax <= fMin {
		fMin, fMax = 0, float64(sr)/2
	}
	melMin := hzToMel(fMin)
	melMax := hzToMel(fMax)
	melPoints := make([]float64, nMels+2)
	for i := 0; i < nMels+2; i++ {
		melPoints[i] = melMin + (melMax-melMin)*float64(i)/float64(nMels+1)
	}
	hzPoints := make([]float64, len(melPoints))
	for i, m := range melPoints {
		hzPoints[i] = melToHz(m)
	}
	bin := make([]int, len(hzPoints))
	for i, hz := range hzPoints {
		bin[i] = int(math.Floor(float64(fftSize+1) * hz / float64(sr)))
		if bin[i] < 0 {
			bin[i] = 0
		}
		if bin[i] >= nFreq {
			bin[i] = nFreq - 1
		}
	}
	for m := 0; m < nMels; m++ {
		start, center, end := bin[m], bin[m+1], bin[m+2]
		if center <= start {
			center = start + 1
		}
		if end <= center {
			end = center + 1
		}
		for k := start; k < center && k < nFreq; k++ {
			bank[m][k] = float64(k-start) / float64(center-start)
		}
		for k := center; k < end && k < nFreq; k++ {
			bank[m][k] = float64(end-k) / float64(end-center)
		}
		sum := 0.0
		for k := 0; k < nFreq; k++ {
			sum += bank[m][k]
		}
		if sum > 0 {
			for k := 0; k < nFreq; k++ {
				bank[m][k] /= sum
			}
		}
	}
	return bank
}
