package speaker

import (
	"context"
	"fmt"
	"log/slog"
	"strings"

	ort "github.com/yalue/onnxruntime_go"

	"funasr-go/internal/config"
	"funasr-go/internal/feature"
)

// Engine 说话人嵌入 ONNX（常见为 FunASR CAM++/ECAPA 导出：fbank [1,T,F] + lengths，输出 [1,D] 或 [1,T,D]）。
type Engine struct {
	log       *slog.Logger
	sess      *ort.DynamicAdvancedSession
	hasLen    bool
	slenInt32 bool
	outName   string
	outRank   int
	fbank     *feature.FbankExtractor
}

// NewEngine 加载 speaker ONNX；未启用或路径空时返回 (nil, nil)；已启用但 ORT 未就绪返回错误。
func NewEngine(log *slog.Logger, cfg *config.Config, ortOK bool) (*Engine, error) {
	if cfg == nil || !cfg.Model.Speaker.Enabled || cfg.Model.Speaker.ONNX == "" {
		return nil, nil
	}
	if !ortOK {
		return nil, fmt.Errorf("speaker: ONNX Runtime 未初始化，无法加载声纹模型")
	}
	onnxPath := cfg.Model.Speaker.ONNX
	in, out, err := ort.GetInputOutputInfo(onnxPath)
	if err != nil {
		return nil, fmt.Errorf("speaker onnx metadata: %w", err)
	}
	speech, slen, sl32, hasLen, err := pickSpkInputs(in)
	if err != nil {
		return nil, err
	}
	outName, outRank, err := pickSpkOutput(out)
	if err != nil {
		return nil, err
	}
	fe := cfg.Model.Feature
	if cfg.Model.Speaker.SampleRate > 0 {
		fe.SampleRate = cfg.Model.Speaker.SampleRate
	}
	if cfg.Model.Speaker.NumMels > 0 {
		fe.NumMels = cfg.Model.Speaker.NumMels
	}
	if cfg.Model.Speaker.FrameLengthMs > 0 {
		fe.FrameLengthMs = cfg.Model.Speaker.FrameLengthMs
	}
	if cfg.Model.Speaker.FrameShiftMs > 0 {
		fe.FrameShiftMs = cfg.Model.Speaker.FrameShiftMs
	}
	if cfg.Model.Speaker.FFTSize > 0 {
		fe.FFTSize = cfg.Model.Speaker.FFTSize
	}
	fbk, err := feature.NewFbankExtractor(feature.FbankConfig{
		SampleRate:    fe.SampleRate,
		NumMels:       fe.NumMels,
		FrameLengthMs: fe.FrameLengthMs,
		FrameShiftMs:  fe.FrameShiftMs,
		FFTSize:       fe.FFTSize,
		FMin:          fe.FMin,
		FMax:          fe.FMax,
		Preemph:       fe.Preemph,
	})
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
	var inNames []string
	if hasLen {
		inNames = []string{speech, slen}
	} else {
		inNames = []string{speech}
	}
	sess, err := ort.NewDynamicAdvancedSession(onnxPath, inNames, []string{outName}, opts)
	if err != nil {
		return nil, fmt.Errorf("speaker session: %w", err)
	}
	if log != nil {
		log.Info("speaker engine ready", "inputs", inNames, "output_rank", outRank, "out", outName)
	}
	return &Engine{
		log:       log,
		sess:      sess,
		hasLen:    hasLen,
		slenInt32: sl32,
		outName:   outName,
		outRank:   outRank,
		fbank:     fbk,
	}, nil
}

func pickSpkInputs(infos []ort.InputOutputInfo) (speech, slen string, slenInt32, hasLen bool, err error) {
	// Embed 仅喂 float32 fbank；导出为 FP16 的声纹模型需另作 dtype 转换。
	isFloatFeats := func(dt ort.TensorElementDataType) bool {
		return dt == ort.TensorElementDataTypeFloat
	}
	spkInputScore := func(name string) int {
		ln := strings.ToLower(name)
		switch {
		case ln == "feats" || ln == "speech" || ln == "fbank":
			return 100
		case strings.Contains(ln, "feat") && !strings.Contains(ln, "mask"):
			return 80
		case strings.Contains(ln, "mask") || strings.Contains(ln, "attn"):
			return -100
		default:
			return 0
		}
	}
	bestName := ""
	bestScore := -1000
	for _, x := range infos {
		if x.OrtValueType != ort.ONNXTypeTensor {
			continue
		}
		if len(x.Dimensions) == 3 && isFloatFeats(x.DataType) {
			s := spkInputScore(x.Name)
			if s > bestScore {
				bestScore = s
				bestName = x.Name
			}
		}
		if len(x.Dimensions) == 1 && (x.DataType == ort.TensorElementDataTypeInt32 || x.DataType == ort.TensorElementDataTypeInt64) {
			slen = x.Name
			slenInt32 = x.DataType == ort.TensorElementDataTypeInt32
			hasLen = true
		}
	}
	speech = bestName
	if speech == "" {
		return "", "", false, false, fmt.Errorf("speaker onnx: no 3D FLOAT feats/speech input")
	}
	return speech, slen, slenInt32, hasLen && slen != "", nil
}

func pickSpkOutput(infos []ort.InputOutputInfo) (name string, rank int, err error) {
	var emb2, any2, any3 string
	for _, x := range infos {
		if x.OrtValueType != ort.ONNXTypeTensor || x.DataType != ort.TensorElementDataTypeFloat {
			continue
		}
		ln := strings.ToLower(x.Name)
		switch len(x.Dimensions) {
		case 2:
			if strings.Contains(ln, "emb") || strings.Contains(ln, "spk") {
				emb2 = x.Name
			} else if any2 == "" {
				any2 = x.Name
			}
		case 3:
			if any3 == "" {
				any3 = x.Name
			}
		}
	}
	switch {
	case emb2 != "":
		return emb2, 2, nil
	case any2 != "":
		return any2, 2, nil
	case any3 != "":
		return any3, 3, nil
	}
	return "", 0, fmt.Errorf("speaker onnx: no 2D/3D float embedding output")
}

// Close 释放会话。
func (e *Engine) Close() error {
	if e == nil || e.sess == nil {
		return nil
	}
	err := e.sess.Destroy()
	e.sess = nil
	return err
}

// Embed 从 16k 单声道 float32 PCM（约 [-1,1]）提取 L2 归一化向量。
func (e *Engine) Embed(ctx context.Context, pcm []float32) ([]float32, error) {
	_ = ctx
	if e == nil || e.sess == nil || e.fbank == nil {
		return nil, fmt.Errorf("speaker engine not ready")
	}
	if len(pcm) < e.fbank.MinSamples() {
		return nil, fmt.Errorf("pcm shorter than one frame")
	}
	scaled := make([]float32, len(pcm))
	for i := range pcm {
		scaled[i] = pcm[i] * 32768.0
	}
	mel := e.fbank.Extract(scaled)
	if len(mel) == 0 {
		return nil, fmt.Errorf("no fbank frames")
	}
	F := len(mel[0])
	T := len(mel)
	flat := make([]float32, 0, T*F)
	for _, row := range mel {
		flat = append(flat, row...)
	}

	speechShape := ort.NewShape(1, int64(T), int64(F))
	inSpeech, err := ort.NewTensor(speechShape, flat)
	if err != nil {
		return nil, err
	}
	defer inSpeech.Destroy()

	inputs := []ort.Value{inSpeech}
	if e.hasLen {
		var inLen ort.Value
		if e.slenInt32 {
			ls := ort.NewShape(1)
			t, err := ort.NewTensor(ls, []int32{int32(T)})
			if err != nil {
				return nil, err
			}
			inLen = t
		} else {
			ls := ort.NewShape(1)
			t, err := ort.NewTensor(ls, []int64{int64(T)})
			if err != nil {
				return nil, err
			}
			inLen = t
		}
		defer inLen.Destroy()
		inputs = append(inputs, inLen)
	}

	outputs := []ort.Value{nil}
	if err := e.sess.Run(inputs, outputs); err != nil {
		return nil, err
	}
	defer func() {
		for _, o := range outputs {
			if o != nil {
				_ = o.Destroy()
			}
		}
	}()

	t := outputs[0].(*ort.Tensor[float32])
	data := t.GetData()
	shp := t.GetShape()
	var vec []float32
	switch len(shp) {
	case 2:
		if int(shp[0]) != 1 {
			return nil, fmt.Errorf("unexpected batch %v", shp)
		}
		vec = append([]float32(nil), data...)
	case 3:
		if int(shp[0]) != 1 {
			return nil, fmt.Errorf("unexpected batch %v", shp)
		}
		tlen, dim := int(shp[1]), int(shp[2])
		vec = meanPoolTime(data, tlen, dim)
	default:
		return nil, fmt.Errorf("output rank %d", len(shp))
	}
	return l2NormalizeCopy(vec), nil
}

func meanPoolTime(data []float32, T, dim int) []float32 {
	if T <= 0 || dim <= 0 {
		return nil
	}
	out := make([]float32, dim)
	for t := 0; t < T; t++ {
		base := t * dim
		for d := 0; d < dim; d++ {
			out[d] += data[base+d]
		}
	}
	inv := 1 / float32(T)
	for d := range out {
		out[d] *= inv
	}
	return out
}
