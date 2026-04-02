package feature

import (
	"fmt"
	"math"

	"github.com/mjibson/go-dsp/fft"
)

// FbankConfig 与 model.feature 及 Paraformer frontend 对齐。
type FbankConfig struct {
	SampleRate    int
	NumMels       int
	FrameLengthMs int
	FrameShiftMs  int
	FFTSize       int
	FMin          float64
	FMax          float64
	Preemph       float64
}

// FbankExtractor 对「已 ×32768 刻度」的波形提取 log-mel（与 FunASR C++ AcceptWaveform 前缩放一致，由调用方完成缩放）。
type FbankExtractor struct {
	cfg          FbankConfig
	nMel         int
	frameLen     int
	frameShift   int
	hamming      []float64
	melWeights   [][]float64
	fftSize      int
	preemph      float64
}

// MinSamples 提取一帧所需最少采样点（帧长）。
func (e *FbankExtractor) MinSamples() int { return e.frameLen }

// NewFbankExtractor 预计算 Mel 滤波器与窗函数。
func NewFbankExtractor(cfg FbankConfig) (*FbankExtractor, error) {
	if cfg.SampleRate <= 0 || cfg.NumMels <= 0 || cfg.FFTSize <= 0 {
		return nil, fmt.Errorf("invalid fbank cfg")
	}
	frameLen := cfg.SampleRate * cfg.FrameLengthMs / 1000
	frameShift := cfg.SampleRate * cfg.FrameShiftMs / 1000
	if frameLen <= 0 || frameShift <= 0 {
		return nil, fmt.Errorf("frame length/shift")
	}
	fmax := cfg.FMax
	if fmax <= 0 {
		fmax = float64(cfg.SampleRate) / 2
	}
	h := make([]float64, frameLen)
	for n := 0; n < frameLen; n++ {
		if frameLen == 1 {
			h[n] = 1
		} else {
			h[n] = 0.54 - 0.46*math.Cos(2*math.Pi*float64(n)/float64(frameLen-1))
		}
	}
	mel := buildMelFilterbank(cfg.SampleRate, cfg.NumMels, cfg.FFTSize, cfg.FMin, fmax)
	return &FbankExtractor{
		cfg:        cfg,
		nMel:       cfg.NumMels,
		frameLen:   frameLen,
		frameShift: frameShift,
		hamming:    h,
		melWeights: mel,
		fftSize:    cfg.FFTSize,
		preemph:    cfg.Preemph,
	}, nil
}

// Extract 对 **已按 FunASR 要求乘以 32768** 的单声道 float32 波形提取 [T][nMels] log mel。
// 预加重在整段音频上连续计算后再分帧，与流式边界一致。
func (e *FbankExtractor) Extract(waveScaled []float32) [][]float32 {
	if len(waveScaled) < e.frameLen {
		return nil
	}
	pre := make([]float64, len(waveScaled))
	for i := range waveScaled {
		if i == 0 {
			pre[i] = float64(waveScaled[i])
			continue
		}
		pre[i] = float64(waveScaled[i]) - e.preemph*float64(waveScaled[i-1])
	}
	nFrames := (len(waveScaled)-e.frameLen)/e.frameShift + 1
	out := make([][]float32, nFrames)
	const eps = 1e-10
	nFreq := e.fftSize/2 + 1
	for t := 0; t < nFrames; t++ {
		start := t * e.frameShift
		frame := make([]float64, e.fftSize)
		for i := 0; i < e.frameLen; i++ {
			frame[i] = pre[start+i] * e.hamming[i]
		}
		spec := fft.FFTReal(frame)
		mel := make([]float32, e.nMel)
		for m := 0; m < e.nMel; m++ {
			sum := 0.0
			for k := 0; k < nFreq && k < len(spec); k++ {
				p := real(spec[k])*real(spec[k]) + imag(spec[k])*imag(spec[k])
				p /= float64(e.fftSize)
				sum += e.melWeights[m][k] * p
			}
			mel[m] = float32(math.Log(math.Max(sum, eps)))
		}
		out[t] = mel
	}
	return out
}
