package vad

import (
	"fmt"
	"os"

	"funasr-go/internal/config"
	"gopkg.in/yaml.v3"
)

// YAMLRoot FSMN VAD config.yaml（与 FunASR 目录一致）。
type YAMLRoot struct {
	FrontendConf struct {
		Fs           int     `yaml:"fs"`
		NMels        int     `yaml:"n_mels"`
		FrameLength  int     `yaml:"frame_length"`
		FrameShift   int     `yaml:"frame_shift"`
		Lfrm         int     `yaml:"lfr_m"`
		Lfrn         int     `yaml:"lfr_n"`
		Window       string  `yaml:"window"`
		Dither       float64 `yaml:"dither"`
	} `yaml:"frontend_conf"`
	ModelConf struct {
		// 省略时在后处理中默认 1（多句），与官方 model 目录 config 一致；显式写 0 为单句模式。
		DetectMode           *int    `yaml:"detect_mode"`
		MaxEndSilenceTime    int     `yaml:"max_end_silence_time"`
		MaxStartSilenceTime  int     `yaml:"max_start_silence_time"`
		MaxSingleSegment     int     `yaml:"max_single_segment_time"`
		SpeechNoiseThres     float64 `yaml:"speech_noise_thres"`
		FrameInMS            int     `yaml:"frame_in_ms"`
		SilToSpeechThres     int     `yaml:"sil_to_speech_time_thres"`
		SpeechToSilThres     int     `yaml:"speech_to_sil_time_thres"`
		WindowSizeMS         int     `yaml:"window_size_ms"`
		Speech2NoiseRatio    float64 `yaml:"speech_2_noise_ratio"`
		DoExtend             int     `yaml:"do_extend"`
		LookbackMSP          int     `yaml:"lookback_time_start_point"`
		LookaheadMSP         int     `yaml:"lookahead_time_end_point"`
		FePriorThres         float64 `yaml:"fe_prior_thres"`
		SilPDFIDs            []int   `yaml:"sil_pdf_ids"`
		SNRThres             float64 `yaml:"snr_thres"`
		DecibelThres         float64 `yaml:"decibel_thres"`
		NoiseFrameNumSNR     int     `yaml:"noise_frame_num_used_for_snr"`
	} `yaml:"model_conf"`
}

func loadVADYAML(path string) (*YAMLRoot, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r YAMLRoot
	if err := yaml.Unmarshal(raw, &r); err != nil {
		return nil, err
	}
	if r.FrontendConf.Fs <= 0 {
		r.FrontendConf.Fs = 16000
	}
	if r.FrontendConf.NMels <= 0 {
		r.FrontendConf.NMels = 80
	}
	if r.FrontendConf.FrameLength <= 0 {
		r.FrontendConf.FrameLength = 25
	}
	if r.FrontendConf.FrameShift <= 0 {
		r.FrontendConf.FrameShift = 10
	}
	if r.FrontendConf.Lfrm <= 0 {
		r.FrontendConf.Lfrm = 5
	}
	if r.FrontendConf.Lfrn <= 0 {
		r.FrontendConf.Lfrn = 1
	}
	if r.ModelConf.MaxEndSilenceTime <= 0 {
		r.ModelConf.MaxEndSilenceTime = 800
	}
	if r.ModelConf.MaxSingleSegment <= 0 {
		r.ModelConf.MaxSingleSegment = 20000
	}
	if r.ModelConf.SpeechNoiseThres == 0 {
		r.ModelConf.SpeechNoiseThres = 0.6
	}
	if r.ModelConf.FrameInMS <= 0 {
		r.ModelConf.FrameInMS = 10
	}
	if r.ModelConf.SilToSpeechThres <= 0 {
		r.ModelConf.SilToSpeechThres = 150
	}
	if r.ModelConf.SpeechToSilThres <= 0 {
		r.ModelConf.SpeechToSilThres = 150
	}
	if r.ModelConf.DetectMode == nil {
		one := 1
		r.ModelConf.DetectMode = &one
	}
	if r.FrontendConf.Lfrm*r.FrontendConf.NMels < 80 {
		return nil, fmt.Errorf("vad yaml: unexpected lfr/n_mels")
	}
	return &r, nil
}

// ApplyStreamVADYAML 连续识别（WebSocket）下调参数：默认将 max_single_segment 从 20s 降到 8s，并拉长句尾静音判定，
// 使「说完话后约 1～2s」内可稳定封段；cfg.stream 非零字段覆盖默认。
func ApplyStreamVADYAML(y *YAMLRoot, cfg *config.Config) {
	if y == nil {
		return
	}
	maxSeg := 8000
	trailSil := 1200
	if cfg != nil {
		if cfg.Stream.VADMaxSegmentMS > 0 {
			maxSeg = cfg.Stream.VADMaxSegmentMS
		}
		if cfg.Stream.VADTrailingSilenceMS > 0 {
			trailSil = cfg.Stream.VADTrailingSilenceMS
		}
	}
	y.ModelConf.MaxSingleSegment = maxSeg
	s2s := y.ModelConf.SpeechToSilThres
	if s2s <= 0 {
		s2s = 150
	}
	y.ModelConf.MaxEndSilenceTime = s2s + trailSil
}
