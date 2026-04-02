package engine

import (
	"context"
	"fmt"
	"log/slog"
	"strings"

	ort "github.com/yalue/onnxruntime_go"

	"funasr-go/internal/config"
	"funasr-go/internal/feature"
)

// ASREngine 离线 Paraformer：Fbank → LFR+CMVN → ONNX → CTC 贪心。
type ASREngine struct {
	log       *slog.Logger
	sess      *ort.DynamicAdvancedSession
	slenInt32 bool
	vocab     []string
	blank     int
	fbank     *feature.FbankExtractor
	lfrM      int
	lfrN      int
	mean      []float32
	invStd    []float32
	featDim   int
}

// NewASREngine 加载 ONNX、词表、CMVN 与特征参数。
func NewASREngine(log *slog.Logger, cfg *config.Config) (*ASREngine, error) {
	if log != nil {
		log.Info("asr engine: loading model", "onnx", cfg.Model.Paraformer.ONNX)
	}
	in, out, err := ort.GetInputOutputInfo(cfg.Model.Paraformer.ONNX)
	if err != nil {
		return nil, fmt.Errorf("onnx metadata %s: %w", cfg.Model.Paraformer.ONNX, err)
	}
	speech, slen, sl32, err := pickInputs(in)
	if err != nil {
		return nil, err
	}
	if len(in) > 2 {
		return nil, fmt.Errorf("paraformer with %d inputs: hotword/emb 版本需额外输入，当前仅支持 2 输入", len(in))
	}
	logits, olens, err := pickOutputs(out)
	if err != nil {
		return nil, err
	}
	feCfg := feature.FbankConfig{
		SampleRate:    cfg.Model.Feature.SampleRate,
		NumMels:       cfg.Model.Feature.NumMels,
		FrameLengthMs: cfg.Model.Feature.FrameLengthMs,
		FrameShiftMs:  cfg.Model.Feature.FrameShiftMs,
		FFTSize:       cfg.Model.Feature.FFTSize,
		FMin:          cfg.Model.Feature.FMin,
		FMax:          cfg.Model.Feature.FMax,
		Preemph:       cfg.Model.Feature.Preemph,
	}
	py, err := feature.LoadParaformerFrontend(cfg.Model.Paraformer.ConfigYAML)
	if err != nil {
		return nil, err
	}
	if py.FrontendConf.Fs > 0 && py.FrontendConf.Fs != feCfg.SampleRate {
		if log != nil {
			log.Warn("sample rate mismatch yaml vs config; using config", "yaml_fs", py.FrontendConf.Fs, "cfg", feCfg.SampleRate)
		}
	}
	fbk, err := feature.NewFbankExtractor(feCfg)
	if err != nil {
		return nil, err
	}
	mean, invStd, err := feature.ParseAmMVNNNet(cfg.Model.Paraformer.CMVN)
	if err != nil {
		return nil, err
	}
	vocab, err := LoadTokensJSON(cfg.Model.Paraformer.Tokens)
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
	if cfg.Model.InterOpThreads > 0 {
		_ = opts.SetInterOpNumThreads(cfg.Model.InterOpThreads)
	}
	inNames := []string{speech, slen}
	outNames := []string{logits, olens}
	sess, err := ort.NewDynamicAdvancedSession(cfg.Model.Paraformer.ONNX, inNames, outNames, opts)
	if err != nil {
		return nil, fmt.Errorf("create session: %w", err)
	}
	lfrM := py.FrontendConf.LFRM
	lfrN := py.FrontendConf.LFRN
	featDim := lfrM * feCfg.NumMels
	if len(mean) != featDim {
		if log != nil {
			log.Warn("cmvn dim vs lfr*mels mismatch", "cmvn", len(mean), "expected", featDim, "lfr_m", lfrM)
		}
	}
	if log != nil {
		log.Info("asr engine ready",
			"inputs", inNames,
			"outputs", outNames,
			"lfr_m", lfrM,
			"lfr_n", lfrN,
			"vocab", len(vocab),
		)
	}
	return &ASREngine{
		log:       log,
		sess:      sess,
		slenInt32: sl32,
		vocab:     vocab,
		blank:     BlankID(vocab),
		fbank:     fbk,
		lfrM:      lfrM,
		lfrN:      lfrN,
		mean:      mean,
		invStd:    invStd,
		featDim:   featDim,
	}, nil
}

func pickInputs(infos []ort.InputOutputInfo) (speech, slen string, slenInt32 bool, err error) {
	for _, x := range infos {
		if x.OrtValueType != ort.ONNXTypeTensor {
			continue
		}
		if len(x.Dimensions) == 3 && x.DataType == ort.TensorElementDataTypeFloat {
			if speech == "" || x.Name == "speech" {
				speech = x.Name
			}
		}
		if len(x.Dimensions) == 1 && (x.DataType == ort.TensorElementDataTypeInt32 || x.DataType == ort.TensorElementDataTypeInt64) {
			slen = x.Name
			slenInt32 = x.DataType == ort.TensorElementDataTypeInt32
		}
	}
	if speech == "" || slen == "" {
		return "", "", false, fmt.Errorf("cannot infer speech/length input from onnx")
	}
	return speech, slen, slenInt32, nil
}

func pickOutputs(infos []ort.InputOutputInfo) (logits, encLen string, err error) {
	for _, x := range infos {
		if x.OrtValueType != ort.ONNXTypeTensor {
			continue
		}
		if len(x.Dimensions) == 3 && x.DataType == ort.TensorElementDataTypeFloat {
			if logits == "" {
				logits = x.Name
			}
		}
		if len(x.Dimensions) == 1 && (x.DataType == ort.TensorElementDataTypeInt32 || x.DataType == ort.TensorElementDataTypeInt64) {
			if encLen == "" {
				encLen = x.Name
			}
		}
	}
	if logits == "" {
		return "", "", fmt.Errorf("cannot find 3D float logits output")
	}
	if encLen == "" {
		return "", "", fmt.Errorf("cannot find 1D encoder length output")
	}
	return logits, encLen, nil
}

// RecognizePCM 识别 16kHz mono float32 PCM（约 [-1,1]）；ctx 用于取消（预留）。
func (e *ASREngine) RecognizePCM(ctx context.Context, pcm []float32) (string, error) {
	_ = ctx
	if len(pcm) < e.fbank.MinSamples()/2 {
		return "", fmt.Errorf("pcm too short")
	}
	// FunASR：波形 ×32768 再提取 fbank
	scaled := make([]float32, len(pcm))
	for i := range pcm {
		scaled[i] = pcm[i] * 32768.0
	}
	if e.log != nil {
		e.log.Debug("recognize: fbank input", "samples", len(scaled))
	}
	mel := e.fbank.Extract(scaled)
	if len(mel) == 0 {
		return "", nil
	}
	lfr := feature.LfrAndCMVN(mel, e.lfrM, e.lfrN, e.mean, e.invStd)
	if len(lfr) == 0 {
		return "", fmt.Errorf("lfr_cmvn produced no frames")
	}
	T := len(lfr)
	flat := make([]float32, 0, T*len(lfr[0]))
	for _, row := range lfr {
		flat = append(flat, row...)
	}
	speechShape := ort.NewShape(1, int64(T), int64(len(lfr[0])))
	inSpeech, err := ort.NewTensor(speechShape, flat)
	if err != nil {
		return "", err
	}
	defer inSpeech.Destroy()

	var inLen ort.Value
	if e.slenInt32 {
		ls := ort.NewShape(1)
		t, err := ort.NewTensor(ls, []int32{int32(T)})
		if err != nil {
			return "", err
		}
		inLen = t
	} else {
		ls := ort.NewShape(1)
		t, err := ort.NewTensor(ls, []int64{int64(T)})
		if err != nil {
			return "", err
		}
		inLen = t
	}
	defer inLen.Destroy()

	outputs := []ort.Value{nil, nil}
	if err := e.sess.Run([]ort.Value{inSpeech, inLen}, outputs); err != nil {
		return "", fmt.Errorf("onnx run: %w", err)
	}
	defer func() {
		for _, o := range outputs {
			if o != nil {
				_ = o.Destroy()
			}
		}
	}()
	logitsT := outputs[0].(*ort.Tensor[float32])
	shape := logitsT.GetShape()
	if len(shape) != 3 {
		return "", fmt.Errorf("logits rank %d", len(shape))
	}
	vocabSize := int(shape[2])
	data := logitsT.GetData()
	var lens int
	switch v := outputs[1].(type) {
	case *ort.Tensor[int32]:
		lens = int(v.GetData()[0])
	case *ort.Tensor[int64]:
		lens = int(v.GetData()[0])
	default:
		return "", fmt.Errorf("unexpected length tensor type %T", outputs[1])
	}
	if lens <= 0 || lens > int(shape[1]) {
		lens = int(shape[1])
	}
	if e.log != nil {
		e.log.Info("recognize: onnx ok", "time_steps", lens, "vocab", vocabSize)
	}
	text := ctcGreedyText(data, lens, vocabSize, e.blank, e.vocab)
	return text, nil
}

func ctcGreedyText(logits []float32, T int, vocabSize, blank int, vocab []string) string {
	var ids []int
	prev := -1
	for t := 0; t < T; t++ {
		base := t * vocabSize
		best, bi := float32(-1e30), 0
		for v := 0; v < vocabSize; v++ {
			x := logits[base+v]
			if x > best {
				best, bi = x, v
			}
		}
		if bi == blank {
			prev = -1
			continue
		}
		if bi == prev {
			continue
		}
		ids = append(ids, bi)
		prev = bi
	}
	var b strings.Builder
	for _, id := range ids {
		if id < 0 || id >= len(vocab) {
			continue
		}
		tok := vocab[id]
		if tok == "<blank>" || tok == "<s>" || tok == "</s>" {
			continue
		}
		if strings.HasSuffix(tok, "@@") {
			b.WriteString(strings.TrimSuffix(tok, "@@"))
		} else {
			b.WriteString(tok)
		}
	}
	return b.String()
}

// Close 释放 ONNX 会话。
func (e *ASREngine) Close() error {
	if e.sess == nil {
		return nil
	}
	err := e.sess.Destroy()
	e.sess = nil
	return err
}
