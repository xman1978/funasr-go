package text

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	ort "github.com/yalue/onnxruntime_go"
	"gopkg.in/yaml.v3"

	"funasr-go/internal/config"
)

// 与 FunASR runtime ct-transformer.cpp 中 TOKEN_LEN 一致。
const puncTokenBatch = 58

// PuncEngine CT-Transformer 标点 ONNX（2 输入或 4 输入变体）。
type PuncEngine struct {
	log          *slog.Logger
	sess         *ort.DynamicAdvancedSession
	id2punc      []string
	notPunc      int
	period       int
	question     int
	comma        int
	dun          int
	candidateNum int
	token2id     map[string]int
	unk          int
	inTokInt32   bool
	inLenInt32   bool
	fourInput    bool
	seg          *SegDictTrie // 可选：jieba 词典前向最大匹配，与 model_conf.seg_jieba 一致
}

type puncYAMLRoot struct {
	ModelConf struct {
		PuncList []string `yaml:"punc_list"`
		SegJieba *bool    `yaml:"seg_jieba"` // nil/true 时尝试加载 onnx 同目录词典；false 则按字切分
	} `yaml:"model_conf"`
}

// NewPuncEngine 加载标点模型。
func NewPuncEngine(log *slog.Logger, cfg *config.Config) (*PuncEngine, error) {
	onnxPath := cfg.Model.Punc.ONNX
	vocabPath := cfg.Model.Punc.Vocab
	yamlPath := cfg.Model.Punc.ConfigYAML
	if yamlPath == "" && onnxPath != "" {
		yamlPath = filepath.Join(filepath.Dir(onnxPath), "config.yaml")
	}
	if onnxPath == "" || vocabPath == "" {
		return nil, fmt.Errorf("punc onnx/vocab path empty")
	}
	rawYaml, err := os.ReadFile(yamlPath)
	if err != nil {
		return nil, fmt.Errorf("punc config yaml: %w", err)
	}
	var yr puncYAMLRoot
	if err := yaml.Unmarshal(rawYaml, &yr); err != nil {
		return nil, fmt.Errorf("punc yaml: %w", err)
	}
	useSegDict := true
	if yr.ModelConf.SegJieba != nil && !*yr.ModelConf.SegJieba {
		useSegDict = false
	}
	id2punc := yr.ModelConf.PuncList
	if len(id2punc) == 0 {
		return nil, fmt.Errorf("punc_list empty in %s", yamlPath)
	}
	tokRaw, err := os.ReadFile(vocabPath)
	if err != nil {
		return nil, fmt.Errorf("punc vocab: %w", err)
	}
	var toks []string
	if err := json.Unmarshal(tokRaw, &toks); err != nil {
		return nil, fmt.Errorf("punc tokens json: %w", err)
	}
	token2id := make(map[string]int, len(toks))
	for i, t := range toks {
		token2id[t] = i
	}
	unk := 0
	for i, t := range toks {
		if t == "<unk>" {
			unk = i
			break
		}
	}
	const (
		notPunc  = 1
		period   = 3
		question = 4
		comma    = 2
		dun      = 5
	)
	if len(id2punc) <= dun {
		return nil, fmt.Errorf("punc_list too short")
	}
	candidateNum := len(id2punc)

	in, out, err := ort.GetInputOutputInfo(onnxPath)
	if err != nil {
		return nil, err
	}
	meta, err := pickPuncSessionMeta(in, out, candidateNum)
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
	sess, err := ort.NewDynamicAdvancedSession(onnxPath, meta.sessionIn, []string{meta.outLogits}, opts)
	if err != nil {
		return nil, fmt.Errorf("punc session: %w", err)
	}
	if log != nil {
		log.Info("punc engine ready", "onnx", onnxPath, "inputs", meta.sessionIn, "punc_classes", candidateNum)
	}
	var seg *SegDictTrie
	if useSegDict {
		dir := filepath.Dir(onnxPath)
		core := filepath.Join(dir, "jieba.c.dict")
		usr := filepath.Join(dir, "jieba_usr_dict")
		if s, err := LoadSegDictTrie(core, usr); err != nil {
			if log != nil {
				log.Warn("punc: simple jieba seg unavailable, char-level tokens", "err", err)
			}
		} else {
			seg = s
			if log != nil {
				log.Info("punc: simple jieba seg", "dict_words", s.Words())
			}
		}
	}
	return &PuncEngine{
		log: log, sess: sess,
		id2punc: id2punc, notPunc: notPunc, period: period, question: question,
		comma: comma, dun: dun, candidateNum: candidateNum,
		token2id: token2id, unk: unk,
		inTokInt32: meta.tokInt32, inLenInt32: meta.lenInt32,
		fourInput: len(meta.sessionIn) == 4,
		seg: seg,
	}, nil
}

type puncMeta struct {
	sessionIn []string
	tokInt32  bool
	lenInt32  bool
	outLogits string
}

// 固定为 [token_ids, text_lengths, mask…] 顺序，与 infer() 中张量构造一致。
func pickPuncSessionMeta(infos []ort.InputOutputInfo, outInfos []ort.InputOutputInfo, cand int) (puncMeta, error) {
	var m puncMeta
	var tokN, lenN string
	var masks []string
	for _, x := range infos {
		if x.OrtValueType != ort.ONNXTypeTensor {
			continue
		}
		d := x.Dimensions
		switch {
		case len(d) == 2 && (x.DataType == ort.TensorElementDataTypeInt32 || x.DataType == ort.TensorElementDataTypeInt64):
			if tokN == "" {
				tokN = x.Name
				m.tokInt32 = x.DataType == ort.TensorElementDataTypeInt32
			}
		case len(d) == 1 && (x.DataType == ort.TensorElementDataTypeInt32 || x.DataType == ort.TensorElementDataTypeInt64):
			if lenN == "" {
				lenN = x.Name
				m.lenInt32 = x.DataType == ort.TensorElementDataTypeInt32
			}
		case len(d) == 4 && x.DataType == ort.TensorElementDataTypeFloat:
			masks = append(masks, x.Name)
		}
	}
	if tokN == "" || lenN == "" {
		return m, fmt.Errorf("punc onnx: cannot find token/length inputs")
	}
	if len(masks) != 0 && len(masks) != 2 {
		return m, fmt.Errorf("punc onnx: expected 0 or 2 mask inputs, got %d", len(masks))
	}
	m.sessionIn = append(m.sessionIn, tokN, lenN)
	m.sessionIn = append(m.sessionIn, masks...)
	var logits string
	for _, x := range outInfos {
		if x.OrtValueType != ort.ONNXTypeTensor || x.DataType != ort.TensorElementDataTypeFloat {
			continue
		}
		if len(x.Dimensions) == 3 {
			last := int(x.Dimensions[2])
			if last == cand || last == 0 {
				logits = x.Name
				break
			}
		}
		if logits == "" && len(x.Dimensions) == 3 {
			logits = x.Name
		}
	}
	if logits == "" {
		return m, fmt.Errorf("punc onnx: cannot find 3D float logits output")
	}
	m.outLogits = logits
	return m, nil
}

// Close 释放会话。
func (e *PuncEngine) Close() error {
	if e == nil || e.sess == nil {
		return nil
	}
	err := e.sess.Destroy()
	e.sess = nil
	return err
}

// AddPunctuation 对整段文本加标点；长句自动分片。
func (e *PuncEngine) AddPunctuation(ctx context.Context, language, raw string) (string, error) {
	return e.AddPunctuationChunked(ctx, language, raw)
}

// AddPunctuationChunked 分片推理；非最后一片不强制补句末句号。
func (e *PuncEngine) AddPunctuationChunked(ctx context.Context, language, raw string) (string, error) {
	_ = ctx
	if e == nil || e.sess == nil {
		return strings.TrimSpace(raw), nil
	}
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", nil
	}
	strOut, ids := puncTokenize(raw, e.token2id, e.unk, e.seg)
	if len(ids) == 0 {
		return "", nil
	}
	padASCIIAdjacency(strOut)
	if len(ids) <= puncTokenBatch {
		return e.addPuncSinglePass(strOut, ids, language, true)
	}
	var parts []string
	for i := 0; i < len(ids); i += puncTokenBatch {
		end := i + puncTokenBatch
		if end > len(ids) {
			end = len(ids)
		}
		terminal := end == len(ids)
		s, err := e.addPuncSinglePass(strOut[i:end], ids[i:end], language, terminal)
		if err != nil {
			return "", err
		}
		parts = append(parts, s)
	}
	return strings.Join(parts, ""), nil
}

func padASCIIAdjacency(strOut []string) {
	for i := 1; i < len(strOut); i++ {
		if strOut[i] == "" {
			continue
		}
		prev, cur := strOut[i-1], strOut[i]
		if prev != "" && isASCIIStr(prev) && isASCIIStr(cur) {
			strOut[i] = " " + cur
		}
	}
}

func (e *PuncEngine) addPuncSinglePass(strOut []string, ids []int32, language string, terminal bool) (string, error) {
	if len(strOut) != len(ids) {
		return "", fmt.Errorf("punc internal: str/ids len mismatch")
	}
	words := append([]string(nil), strOut...)
	padASCIIAdjacency(words)

	punction, err := e.infer(ids)
	if err != nil {
		return "", err
	}
	if len(punction) != len(words) {
		return "", fmt.Errorf("punc: logits len %d vs words %d", len(punction), len(words))
	}

	var b strings.Builder
	for i := 0; i < len(words); i++ {
		b.WriteString(words[i])
		if i < len(punction) && punction[i] != e.notPunc {
			b.WriteString(e.id2punc[punction[i]])
		}
	}
	out := b.String()
	if terminal {
		runes := []rune(out)
		if len(runes) > 0 {
			lastTok := string(runes[len(runes)-1])
			if lastTok == e.id2punc[e.comma] || lastTok == e.id2punc[e.dun] {
				out = string(runes[:len(runes)-1]) + e.id2punc[e.period]
			} else if lastTok != e.id2punc[e.period] && lastTok != e.id2punc[e.question] {
				out += e.id2punc[e.period]
			}
		}
	}
	if language == "en-bpe" {
		repl := []struct{ zh, en string }{
			{e.id2punc[e.comma], ","},
			{e.id2punc[e.period], "."},
			{e.id2punc[e.dun], ","},
			{e.id2punc[e.question], "?"},
		}
		for _, p := range repl {
			out = strings.ReplaceAll(out, p.zh, p.en)
		}
	}
	return out, nil
}

func (e *PuncEngine) infer(ids []int32) ([]int, error) {
	T := len(ids)
	if T == 0 {
		return nil, nil
	}
	shape := ort.NewShape(1, int64(T))
	var tokIn ort.Value
	if e.inTokInt32 {
		t, er := ort.NewTensor(shape, ids)
		if er != nil {
			return nil, er
		}
		tokIn = t
	} else {
		ids64 := make([]int64, len(ids))
		for i := range ids {
			ids64[i] = int64(ids[i])
		}
		t, er := ort.NewTensor(shape, ids64)
		if er != nil {
			return nil, er
		}
		tokIn = t
	}
	defer tokIn.Destroy()

	var lenIn ort.Value
	if e.inLenInt32 {
		ls := ort.NewShape(1)
		t, er := ort.NewTensor(ls, []int32{int32(T)})
		if er != nil {
			return nil, er
		}
		lenIn = t
	} else {
		ls := ort.NewShape(1)
		t, er := ort.NewTensor(ls, []int64{int64(T)})
		if er != nil {
			return nil, er
		}
		lenIn = t
	}
	defer lenIn.Destroy()

	inputs := []ort.Value{tokIn, lenIn}
	if e.fourInput {
		mask := vadMaskFloat(T, 0)
		dim4 := ort.NewShape(1, 1, int64(T), int64(T))
		m0, er := ort.NewTensor(dim4, mask)
		if er != nil {
			return nil, er
		}
		defer m0.Destroy()
		m1, er := ort.NewTensor(dim4, mask)
		if er != nil {
			return nil, er
		}
		defer m1.Destroy()
		inputs = append(inputs, m0, m1)
	}

	outputs := []ort.Value{nil}
	if err := e.sess.Run(inputs, outputs); err != nil {
		return nil, fmt.Errorf("punc onnx run: %w", err)
	}
	defer func() {
		for _, o := range outputs {
			if o != nil {
				_ = o.Destroy()
			}
		}
	}()

	logitsT := outputs[0].(*ort.Tensor[float32])
	shp := logitsT.GetShape()
	if len(shp) != 3 {
		return nil, fmt.Errorf("punc logits rank %d", len(shp))
	}
	data := logitsT.GetData()
	d0, d1, d2 := int(shp[0]), int(shp[1]), int(shp[2])
	cand := e.candidateNum
	out := make([]int, T)

	// [1, T, C]
	if d2 == cand || (d2 == 0 && cand > 0) {
		if d2 == 0 {
			d2 = cand
		}
		if d1 < T {
			return nil, fmt.Errorf("punc logits time %d < ids %d", d1, T)
		}
		for t := 0; t < T; t++ {
			base := t * d2
			best, bi := float32(-1e30), 0
			for v := 0; v < d2; v++ {
				x := data[base+v]
				if x > best {
					best, bi = x, v
				}
			}
			out[t] = bi
		}
		return out, nil
	}
	// [1, C, T]
	if d1 == cand || (d1 == 0 && cand > 0) {
		if d1 == 0 {
			d1 = cand
		}
		if d2 < T {
			return nil, fmt.Errorf("punc logits time %d < ids %d", d2, T)
		}
		for t := 0; t < T; t++ {
			best, bi := float32(-1e30), 0
			for v := 0; v < d1; v++ {
				x := data[v*d2+t]
				if x > best {
					best, bi = x, v
				}
			}
			out[t] = bi
		}
		_ = d0
		return out, nil
	}
	return nil, fmt.Errorf("punc logits shape [%d,%d,%d] vs cand %d", d0, d1, d2, cand)
}

func vadMaskFloat(T, vadPos int) []float32 {
	out := make([]float32, T*T)
	for i := range out {
		out[i] = 1
	}
	if vadPos <= 0 || vadPos >= T {
		return out
	}
	for i := 0; i < vadPos-1; i++ {
		for j := vadPos; j < T; j++ {
			out[i*T+j] = 0
		}
	}
	return out
}

func puncTokenize(text string, token2id map[string]int, unk int, seg *SegDictTrie) ([]string, []int32) {
	var strOut []string
	parts := strings.Split(text, " ")
	for _, item := range parts {
		if item == "" {
			continue
		}
		if seg != nil && seg.words > 0 {
			if chunks := seg.segmentMixed(item); len(chunks) > 0 {
				strOut = append(strOut, chunks...)
				continue
			}
		}
		strOut = append(strOut, puncTokenizeItemChars(item)...)
	}
	ids := make([]int32, len(strOut))
	for i, w := range strOut {
		id := unk
		if v, ok := token2id[w]; ok {
			id = v
		} else if v, ok := token2id[strings.ToLower(w)]; ok {
			id = v
		}
		ids[i] = int32(id)
	}
	return strOut, ids
}

func puncTokenizeItemChars(item string) []string {
	var strOut []string
	for i := 0; i < len(item); {
		b := item[i]
		if b < utf8.RuneSelf && b != 0 {
			j := i
			for j < len(item) && item[j] < utf8.RuneSelf && item[j] != 0 {
				j++
			}
			strOut = append(strOut, item[i:j])
			i = j
			continue
		}
		r, sz := utf8.DecodeRuneInString(item[i:])
		if r == utf8.RuneError && sz == 1 {
			i++
			continue
		}
		strOut = append(strOut, string(r))
		i += sz
	}
	return strOut
}

func isASCIIStr(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}
