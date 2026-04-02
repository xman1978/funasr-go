package vad

import (
	"context"
	"fmt"
	"log/slog"
	"os"

	ort "github.com/yalue/onnxruntime_go"

	"funasr-go/internal/config"
	"funasr-go/internal/feature"
)

const cacheElems = 128 * 19 * 1

// FsmnVAD FunASR FSMN VAD ONNX：fbank + LFR-CMVN + 4 路 cache输入，输出帧级语音 logit。
type FsmnVAD struct {
	log        *slog.Logger
	sess       *ort.DynamicAdvancedSession
	yml        *YAMLRoot
	fbank      *feature.FbankExtractor
	mean       []float32
	invStd     []float32
	lfrM       int
	lfrN       int
	inNames    []string
	outNames   []string
	sampleRate int
}

// NewFsmnVAD 从 cfg.model.vad 加载；失败时返回 (nil, nil)。
func NewFsmnVAD(log *slog.Logger, cfg *config.Config, ortOK bool) (*FsmnVAD, error) {
	if !ortOK || cfg == nil || cfg.Model.VAD.ONNX == "" {
		return nil, nil
	}
	if _, err := os.Stat(cfg.Model.VAD.ONNX); err != nil {
		if log != nil {
			log.Warn("fsmn vad: onnx not found", "path", cfg.Model.VAD.ONNX)
		}
		return nil, nil
	}
	cfgPath := cfg.Model.VAD.ConfigYAML
	if cfgPath == "" {
		return nil, fmt.Errorf("vad config_yaml empty")
	}
	yml, err := loadVADYAML(cfgPath)
	if err != nil {
		return nil, fmt.Errorf("vad yaml: %w", err)
	}
	mean, invStd, err := feature.ParseAmMVNNNet(cfg.Model.VAD.CMVN)
	if err != nil {
		return nil, fmt.Errorf("vad cmvn: %w", err)
	}
	fd := yml.FrontendConf
	fbk, err := feature.NewFbankExtractor(feature.FbankConfig{
		SampleRate:    fd.Fs,
		NumMels:       fd.NMels,
		FrameLengthMs: fd.FrameLength,
		FrameShiftMs:  fd.FrameShift,
		FFTSize:       512,
		FMin:          0,
		FMax:          0,
		Preemph:       0.97,
	})
	if err != nil {
		return nil, err
	}
	featDim := fd.Lfrm * fd.NMels
	if len(mean) != featDim || len(invStd) != featDim {
		return nil, fmt.Errorf("vad cmvn dim %d vs lfr_m*n_mels %d", len(mean), featDim)
	}

	inMetas, outMetas, err := ort.GetInputOutputInfo(cfg.Model.VAD.ONNX)
	if err != nil {
		return nil, err
	}
	inNames, err := pickVADInputs(inMetas)
	if err != nil {
		return nil, err
	}
	outNames, err := pickVADOutputs(outMetas)
	if err != nil {
		return nil, err
	}

	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, err
	}
	defer opts.Destroy()
	_ = opts.SetCpuMemArena(false)
	if cfg.Model.IntraOpThreads > 0 {
		_ = opts.SetIntraOpNumThreads(cfg.Model.IntraOpThreads)
	}
	sess, err := ort.NewDynamicAdvancedSession(cfg.Model.VAD.ONNX, inNames, outNames, opts)
	if err != nil {
		return nil, fmt.Errorf("vad session: %w", err)
	}

	if log != nil {
		log.Info("fsmn vad ready", "lfr", []int{fd.Lfrm, fd.Lfrn}, "in", inNames, "out", outNames)
	}
	return &FsmnVAD{
		log:        log,
		sess:       sess,
		yml:        yml,
		fbank:      fbk,
		mean:       mean,
		invStd:     invStd,
		lfrM:       fd.Lfrm,
		lfrN:       fd.Lfrn,
		inNames:    inNames,
		outNames:   outNames,
		sampleRate: fd.Fs,
	}, nil
}

// NewFsmnVADStream 与 NewFsmnVAD 相同资源，但对 yml 应用 ApplyStreamVADYAML（供 WebSocket 连续识别）。
func NewFsmnVADStream(log *slog.Logger, cfg *config.Config, ortOK bool) (*FsmnVAD, error) {
	v, err := NewFsmnVAD(log, cfg, ortOK)
	if v == nil || err != nil {
		return v, err
	}
	ApplyStreamVADYAML(v.yml, cfg)
	if log != nil {
		m := v.yml.ModelConf
		log.Info("fsmn vad stream profile", "max_single_segment_ms", m.MaxSingleSegment,
			"max_end_silence_ms", m.MaxEndSilenceTime, "speech_to_sil_ms", m.SpeechToSilThres)
	}
	return v, nil
}

func pickVADInputs(infos []ort.InputOutputInfo) ([]string, error) {
	// 按 ONNX 文件中的顺序收集：1 个 3D feats + 4 个 4D cache（与 FunASR 导出一致）。
	var names []string
	for _, x := range infos {
		if x.OrtValueType != ort.ONNXTypeTensor || x.DataType != ort.TensorElementDataTypeFloat {
			continue
		}
		switch len(x.Dimensions) {
		case 3:
			names = append(names, x.Name)
		case 4:
			if dimOKForCache(x.Dimensions) {
				names = append(names, x.Name)
			}
		}
	}
	if len(names) != 5 {
		return nil, fmt.Errorf("vad onnx: need 5 float inputs (feats+4 cache), got %d %v", len(names), names)
	}
	return names, nil
}

func pickVADOutputs(outs []ort.InputOutputInfo) ([]string, error) {
	var names []string
	for _, x := range outs {
		if x.OrtValueType != ort.ONNXTypeTensor || x.DataType != ort.TensorElementDataTypeFloat {
			continue
		}
		switch len(x.Dimensions) {
		case 3:
			names = append(names, x.Name)
		case 4:
			if dimOKForCache(x.Dimensions) {
				names = append(names, x.Name)
			}
		}
	}
	if len(names) != 5 {
		return nil, fmt.Errorf("vad onnx: need 5 float outputs (probs+4 cache), got %d %v", len(names), names)
	}
	return names, nil
}

func dimOKForCache(dim []int64) bool {
	if len(dim) != 4 {
		return false
	}
	d1, d2 := dim[1], dim[2]
	ok1 := d1 == 128 || d1 == -1
	ok2 := d2 == 19 || d2 == -1
	return ok1 && ok2
}

// Close 释放 ORT 会话。
func (v *FsmnVAD) Close() error {
	if v == nil || v.sess == nil {
		return nil
	}
	err := v.sess.Destroy()
	v.sess = nil
	return err
}

// DetectSegments 对整段 mono PCM（约 [-1,1]）返回语音区间（毫秒，相对片段起点）。
func (v *FsmnVAD) DetectSegments(ctx context.Context, pcm []float32) ([]Segment, error) {
	_ = ctx
	if v == nil || v.sess == nil {
		return nil, fmt.Errorf("vad not initialized")
	}
	if len(pcm) < v.fbank.MinSamples() {
		return WholeUtterance(len(pcm), v.sampleRate), nil
	}
	scaled := make([]float32, len(pcm))
	for i := range pcm {
		scaled[i] = pcm[i] * 32768.0
	}
	mel := v.fbank.Extract(scaled)
	if len(mel) == 0 {
		return WholeUtterance(len(pcm), v.sampleRate), nil
	}
	lfr := feature.LfrAndCMVN(mel, v.lfrM, v.lfrN, v.mean, v.invStd)
	if len(lfr) == 0 {
		return WholeUtterance(len(pcm), v.sampleRate), nil
	}
	T := len(lfr)
	F := len(lfr[0])
	flat := make([]float32, 0, T*F)
	for _, row := range lfr {
		flat = append(flat, row...)
	}

	speechShape := ort.NewShape(1, int64(T), int64(F))
	inSpeech, err := ort.NewTensor(speechShape, flat)
	if err != nil {
		return nil, err
	}
	defer inSpeech.Destroy()

	cacheShape := ort.NewShape(1, 128, 19, 1)
	inputs := []ort.Value{inSpeech}
	for i := 0; i < 4; i++ {
		z := make([]float32, cacheElems)
		t, err := ort.NewTensor(cacheShape, z)
		if err != nil {
			for _, x := range inputs[1:] {
				_ = x.Destroy()
			}
			return nil, err
		}
		inputs = append(inputs, t)
	}
	defer func() {
		for _, x := range inputs[1:] {
			if x != nil {
				_ = x.Destroy()
			}
		}
	}()

	outs := make([]ort.Value, len(v.outNames))
	if err := v.sess.Run(inputs, outs); err != nil {
		return nil, err
	}
	defer func() {
		for _, o := range outs {
			if o != nil {
				_ = o.Destroy()
			}
		}
	}()

	tens := outs[0].(*ort.Tensor[float32])
	data := tens.GetData()
	shp := tens.GetShape()
	probs, layout, err := extractVADProbFrames(data, shp, T)
	if err != nil {
		return nil, err
	}
	if v.log != nil {
		if layout == "CT" {
			v.log.Info("vad prob tensor was [1,C,T], using per-frame rows", "frames", len(probs), "feat_T", T)
		} else if len(probs) > 0 && len(probs[0]) > 8 {
			v.log.Debug("vad prob monophone layout", "frames", len(probs), "class_dim", len(probs[0]), "layout", layout)
		} else if len(probs) != T {
			v.log.Debug("vad prob frame count vs feat", "prob_frames", len(probs), "feat_T", T, "layout", layout)
		}
	}
	segs := probsToSegments(probs, v.yml)
	if len(segs) == 0 {
		maxMS := len(pcm) * 1000 / v.sampleRate
		step := v.yml.ModelConf.MaxSingleSegment
		if step <= 0 {
			step = 20000
		}
		segs = SegmentByMaxDurationMS(maxMS, step)
		if v.log != nil {
			v.log.Info("vad: prob decode empty, time-axis fallback", "segments", len(segs), "step_ms", step)
		}
	}
	return clampSegsToPCMSpan(segs, len(pcm), v.sampleRate), nil
}

func clampSegsToPCMSpan(segs []Segment, nPcm, sr int) []Segment {
	if sr <= 0 {
		sr = 16000
	}
	maxMS := nPcm * 1000 / sr
	out := make([]Segment, 0, len(segs))
	for _, s := range segs {
		a, b := s.StartMS, s.EndMS
		if a < 0 {
			a = 0
		}
		if b > maxMS {
			b = maxMS
		}
		if b > a {
			out = append(out, Segment{StartMS: a, EndMS: b})
		}
	}
	return out
}
