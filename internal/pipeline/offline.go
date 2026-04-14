package pipeline

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"funasr-go/internal/audio"
	"funasr-go/internal/engine"
	"funasr-go/internal/speaker"
	"funasr-go/internal/text"
	"funasr-go/internal/vad"
)

const sampleRate = 16000

// Offline 离线管线：VAD 切段 → 每段 ASR → 标点 → 按句输出（起止时间、说话人）。
type Offline struct {
	log                *slog.Logger
	pool               *engine.Pool
	audio              *audio.Processor
	punc               *text.PuncRestorer
	ruleITN            *text.RuleITN
	vadPool            *vad.FsmnVADPool
	spk                *speaker.Service
	asrChunkSamples    int // 单段 ASR 最长样本数（长 VAD 段内再切）
	segmentConcurrency int // VAD 段并行 ASR 上限（与 engine pool 取小）
}

// NewOffline vadPool 非空时用 FSMN VAD 池切段；否则整段为一条语音。
// asrChunkSamples：Paraformer 单次推理 PCM 上限（样本数）；<=0 时用 120s。
func NewOffline(log *slog.Logger, pool *engine.Pool, proc *audio.Processor, punc *text.PuncRestorer, ruleITN *text.RuleITN, asrChunkSamples int, vadPool *vad.FsmnVADPool, spk *speaker.Service, segmentConcurrency int) *Offline {
	if asrChunkSamples <= 0 {
		asrChunkSamples = 120 * sampleRate
	}
	if segmentConcurrency < 1 {
		segmentConcurrency = 1
	}
	return &Offline{log: log, pool: pool, audio: proc, punc: punc, ruleITN: ruleITN, vadPool: vadPool, spk: spk, asrChunkSamples: asrChunkSamples, segmentConcurrency: segmentConcurrency}
}

// Close 释放 VAD、说话人、标点等资源。
func (o *Offline) Close() error {
	if o == nil {
		return nil
	}
	var errs []error
	if o.vadPool != nil {
		o.vadPool.Close()
		o.vadPool = nil
	}
	if o.spk != nil {
		if e := o.spk.Close(); e != nil {
			errs = append(errs, e)
		}
	}
	if o.punc != nil {
		if e := o.punc.Close(); e != nil {
			errs = append(errs, e)
		}
	}
	return errors.Join(errs...)
}

// TranscribeAudioPath 从磁盘路径读取音频；format 为 "wav"|"pcm" 或 FFmpeg demuxer 名（如 mp3、mov、matroska、mpegts）。
func (o *Offline) TranscribeAudioPath(ctx context.Context, path, format string) ([]AsrText, error) {
	if o.pool == nil {
		return nil, fmt.Errorf("engine pool not ready")
	}
	format = strings.ToLower(format)
	if o.log != nil {
		o.log.Info("pipeline: decode start", "path", path, "format", format)
	}
	pcm, _, err := o.audio.DecodeFile(path, format)
	if err != nil {
		return nil, err
	}
	return o.transcribeFromPCM(ctx, pcm)
}

// TranscribeAudioBytes 解码后在 16k mono PCM 上识别（内存路径）。
func (o *Offline) TranscribeAudioBytes(ctx context.Context, data []byte, format string) ([]AsrText, error) {
	if o.pool == nil {
		return nil, fmt.Errorf("engine pool not ready")
	}
	format = strings.ToLower(format)
	if o.log != nil {
		o.log.Info("pipeline: decode start", "bytes", len(data), "format", format)
	}
	pcm, _, err := o.audio.Decode(data, format)
	if err != nil {
		return nil, err
	}
	return o.transcribeFromPCM(ctx, pcm)
}

func (o *Offline) transcribeFromPCM(ctx context.Context, pcm []float32) ([]AsrText, error) {
	if o.log != nil {
		o.log.Info("pipeline: decode done", "samples", len(pcm), "duration_sec", float64(len(pcm))/float64(sampleRate))
	}
	fullDurMS := len(pcm) * 1000 / sampleRate

	vadSegs, err := o.detectSpeechSegments(ctx, pcm)
	if err != nil {
		if o.log != nil {
			o.log.Warn("pipeline: vad failed, using whole utterance", "err", err)
		}
		vadSegs = vad.WholeUtterance(len(pcm), sampleRate)
	}
	if o.log != nil {
		if o.vadPool == nil {
			o.log.Debug("offline vad disabled (no vad pool), using whole utterance", "segments", len(vadSegs))
		} else if err != nil {
			o.log.Debug("offline vad detect failed, fallback whole utterance", "segments", len(vadSegs))
		} else {
			o.log.Debug("offline vad detect ok", "segments", len(vadSegs))
		}
	}
	if o.log != nil {
		o.log.Info("pipeline: vad speech segments", "n", len(vadSegs))
	}

	spkAssign := (*speaker.TaskAssigner)(nil)
	if o.spk != nil {
		spkAssign = o.spk.NewTaskAssigner()
	}

	type segWork struct {
		sg    vad.Segment
		chunk []float32
		raw   string
		err   error
	}
	works := make([]segWork, 0, len(vadSegs))
	for _, sg := range vadSegs {
		chunk := vad.SlicePCM(pcm, sampleRate, sg)
		if o.log != nil {
			o.log.Debug("offline vad segment",
				"seg_ms", sg.EndMS-sg.StartMS,
				"seg_begin_ms", sg.StartMS,
				"seg_end_ms", sg.EndMS,
				"seg_samples", len(chunk),
			)
		}
		if len(chunk) < o.minSamples() {
			continue
		}
		works = append(works, segWork{sg: sg, chunk: chunk})
	}

	par := 1
	if o.pool != nil {
		par = o.segmentConcurrency
		if poolCap := o.pool.MaxSize(); poolCap > 0 && par > poolCap {
			par = poolCap
		}
		if par < 1 {
			par = 1
		}
	}
	if len(works) > 1 && par > 1 {
		sem := make(chan struct{}, par)
		var wg sync.WaitGroup
		for i := range works {
			wg.Add(1)
			sem <- struct{}{}
			go func(i int) {
				defer wg.Done()
				defer func() { <-sem }()
				r, e := o.recognizeSegmentPCM(ctx, works[i].chunk)
				if e != nil {
					works[i].err = e
					return
				}
				works[i].raw = strings.TrimSpace(r)
			}(i)
		}
		wg.Wait()
	} else {
		for i := range works {
			r, e := o.recognizeSegmentPCM(ctx, works[i].chunk)
			if e != nil {
				works[i].err = e
				continue
			}
			works[i].raw = strings.TrimSpace(r)
		}
	}

	now := time.Now().UnixMilli()
	var out []AsrText
	sid := 0

	for _, w := range works {
		if w.err != nil {
			return nil, w.err
		}
		raw := w.raw
		if raw == "" {
			continue
		}
		sg := w.sg
		chunk := w.chunk
		if o.log != nil && len(chunk) > o.asrChunkSamples {
			n := (len(chunk) + o.asrChunkSamples - 1) / o.asrChunkSamples
			o.log.Info("pipeline: long vad segment, asr sub-chunks", "vad_ms", sg.EndMS-sg.StartMS, "sub_chunks", n, "max_sec", o.asrChunkSamples/sampleRate)
		}

		txt := raw
		if o.punc != nil {
			var e error
			txt, e = o.punc.AddPunctuation(ctx, txt, "zh-cn")
			if e != nil {
				return nil, e
			}
		}
		if o.ruleITN != nil {
			txt = o.ruleITN.Normalize(txt)
		}
		vpr := ""
		if spkAssign != nil {
			vpr = spkAssign.Label(ctx, chunk)
		}

		sentences := text.SplitSentences(txt)
		times := splitTimesByRunes(sg.StartMS, sg.EndMS, sentences)
		for i, st := range sentences {
			st = strings.TrimSpace(st)
			if st == "" || i >= len(times) {
				continue
			}
			sid++
			out = append(out, AsrText{
				SentenceID: sid,
				StatusCode: 0,
				BeginTime:  times[i].a,
				EndTime:    times[i].b,
				Text:       st,
				Timespan:   now,
				VprName:    vpr,
			})
		}
	}

	if len(out) == 0 {
		return []AsrText{{
			SentenceID: 1,
			StatusCode: 0,
			BeginTime:  0,
			EndTime:    fullDurMS,
			Text:       "",
			Timespan:   now,
		}}, nil
	}
	return out, nil
}

func (o *Offline) detectSpeechSegments(ctx context.Context, pcm []float32) ([]vad.Segment, error) {
	if o.vadPool == nil {
		return vad.WholeUtterance(len(pcm), sampleRate), nil
	}
	v, err := o.vadPool.Get(ctx)
	if err != nil {
		return nil, err
	}
	defer o.vadPool.Put(v)
	return v.DetectSegments(ctx, pcm)
}

type msSpan struct {
	a, b int
}

func splitTimesByRunes(startMS, endMS int, parts []string) []msSpan {
	if len(parts) == 0 {
		return nil
	}
	if len(parts) == 1 {
		return []msSpan{{startMS, endMS}}
	}
	ws := make([]int, len(parts))
	total := 0
	for i, p := range parts {
		ws[i] = text.RuneLen(p)
		total += ws[i]
	}
	dur := endMS - startMS
	if dur <= 0 {
		dur = 1
	}
	out := make([]msSpan, len(parts))
	if total == 0 {
		step := dur / len(parts)
		if step < 1 {
			step = 1
		}
		t := startMS
		for i := range parts {
			out[i].a = t
			out[i].b = t + step
			if i == len(parts)-1 {
				out[i].b = endMS
			}
			t = out[i].b
		}
		return out
	}
	acc := 0
	for i, w := range ws {
		t0 := startMS + dur*acc/total
		acc += w
		t1 := startMS + dur*acc/total
		if i == len(parts)-1 {
			t1 = endMS
		}
		out[i] = msSpan{t0, t1}
	}
	return out
}

func (o *Offline) minSamples() int {
	return 400
}

// recognizeSegmentPCM 对一段连续语音做识别；超过 asrChunkSamples 时按块推理并拼接（避免超长单次 Forward 卡死/超时）。
func (o *Offline) recognizeSegmentPCM(ctx context.Context, pcm []float32) (string, error) {
	max := o.asrChunkSamples
	if max <= 0 {
		max = 120 * sampleRate
	}
	if len(pcm) <= max {
		if o.log != nil {
			o.log.Debug("offline asr chunk", "chunk_samples", len(pcm), "chunk_ms", len(pcm)*1000/sampleRate, "sub_idx", 0, "sub_total", 1)
		}
		eng, err := o.pool.Get(ctx)
		if err != nil {
			return "", err
		}
		defer o.pool.Put(eng)
		return eng.RecognizePCM(ctx, pcm)
	}
	var b strings.Builder
	total := (len(pcm) + max - 1) / max
	for start, idx := 0, 0; start < len(pcm); start, idx = start+max, idx+1 {
		end := start + max
		if end > len(pcm) {
			end = len(pcm)
		}
		sub := pcm[start:end]
		if len(sub) < o.minSamples() {
			continue
		}
		if o.log != nil {
			o.log.Debug("offline asr chunk", "chunk_samples", len(sub), "chunk_ms", len(sub)*1000/sampleRate, "sub_idx", idx+1, "sub_total", total)
		}
		eng, err := o.pool.Get(ctx)
		if err != nil {
			return "", err
		}
		part, err := func() (string, error) {
			defer o.pool.Put(eng)
			return eng.RecognizePCM(ctx, sub)
		}()
		if err != nil {
			return "", err
		}
		part = strings.TrimSpace(part)
		if part != "" {
			b.WriteString(part)
		}
	}
	return b.String(), nil
}
