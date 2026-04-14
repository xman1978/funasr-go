package stream

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"log/slog"
	"math"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"funasr-go/internal/app"
	"funasr-go/internal/config"
	"funasr-go/internal/vad"

	"github.com/coder/websocket"
)

// AuthFrame 首帧 §6.2.2。
type AuthFrame struct {
	Type       int    `json:"type"`
	SampleRate int    `json:"samplerate"`
	MicName    string `json:"micName"`
	Bit        int    `json:"bit"`
	AudioType  string `json:"audioType"`
}

const wsEndStreamType = 1102 // 客户端结束会话：服务端刷完尾段后关闭连接。

// 《实时音频流识别》旧版：head 与 data 分开发送；1100 初始化，1200 结束，1300 后紧跟二进制音频。
const (
	wsLegacyHeadInit  = 1100
	wsLegacyHeadClose = 1200
	wsLegacyHeadAudio = 1300
)

const (
	wsSampleRate     = 16000
	wsMinASRSamples  = 400
	wsStreamHangover = 140 // ms；稳健优先，减少句内误切。
	wsNoVADChunkSec  = 4   // 无 VAD 时按固定秒切块识别。
	wsSilenceRMS     = 0.001
)

// segmentTask 异步识别：PCM 已拷贝，与环形缓冲解耦，便于说下一句时上句在后台跑完 ASR。
type segmentTask struct {
	pcm      []float32
	beginAbs int
	endAbs   int
	micName  string
}

func wsFlushMinSamples(cfg *config.Config) int {
	ms := 400
	if cfg != nil && cfg.Stream.FlushMinMs > 0 {
		ms = cfg.Stream.FlushMinMs
	}
	if ms < 200 {
		ms = 200
	}
	return wsSampleRate * ms / 1000
}

func wsForceCutSamples(cfg *config.Config) int {
	ms := 2800
	if cfg != nil && cfg.Stream.VADMaxSegmentMS > 0 {
		ms = cfg.Stream.VADMaxSegmentMS
	}
	if ms < 1800 {
		ms = 1800
	}
	return wsSampleRate * ms / 1000
}

// AuthOK / 失败响应 §6.2.3。
type authResp struct {
	Code     int    `json:"code"`
	Msg      string `json:"msg"`
	HeadType int    `json:"headtype,omitempty"` // 与 code 同值，兼容旧版文档示例（OnMessage 用 headtype 判断）
}

// ResultFrame §6.2.5。
type ResultFrame struct {
	Code       int    `json:"code"`
	Msg        string `json:"msg"`
	Name       string `json:"name"`
	SentenceID int    `json:"sentence_id"`
	StatusCode int    `json:"status_code"`
	BeginTime  int    `json:"begin_time"`
	EndTime    int    `json:"end_time"`
	Text       string `json:"text"`
	Timespan   int64  `json:"timespan"`
	HeadType   int    `json:"headtype,omitempty"` // 与 code 同值，兼容旧版客户端
}

// legacyInitBody 旧版第二帧（或单帧）参数；表头 typo sameplerate 亦兼容。
type legacyInitBody struct {
	HeadType    int    `json:"headtype"`
	Samplerate  int    `json:"samplerate"`
	Sameplerate int    `json:"sameplerate"`
	MicName     string `json:"micName"`
	Bit         int    `json:"bit"`
	AudioType   string `json:"audioType"`
}

func (l *legacyInitBody) legacySampleRate() int {
	if l.Samplerate != 0 {
		return l.Samplerate
	}
	return l.Sameplerate
}

func mapLegacyInitToAuth(b *legacyInitBody) AuthFrame {
	return AuthFrame{
		Type:       1100,
		SampleRate: b.legacySampleRate(),
		MicName:    b.MicName,
		Bit:        b.Bit,
		AudioType:  b.AudioType,
	}
}

func validateAuthParams(af *AuthFrame) error {
	if af.SampleRate != 0 && af.SampleRate != 16000 {
		return errors.New("samplerate must be 16000")
	}
	if af.Bit != 0 && af.Bit != 16 {
		return errors.New("only 16-bit pcm")
	}
	return nil
}

// wsParseAuth 支持：① 新版单帧 {"type":1100,...}；② 旧版先 {"headtype":1100} 再发参数 JSON；③ 旧版单帧 {"headtype":1100,...参数 }。
func wsParseAuth(c *websocket.Conn, ctx context.Context, first []byte) (af AuthFrame, legacy bool, err error) {
	if err := json.Unmarshal(first, &af); err == nil && af.Type == 1100 {
		return af, false, validateAuthParams(&af)
	}
	var probe struct {
		HeadType int `json:"headtype"`
		Type     int `json:"type"`
	}
	if json.Unmarshal(first, &probe) != nil {
		return af, false, errors.New("invalid auth json")
	}
	if probe.Type != 0 {
		return af, false, errors.New("invalid auth")
	}
	var raw map[string]json.RawMessage
	if json.Unmarshal(first, &raw) != nil {
		return af, false, errors.New("invalid auth json")
	}
	if probe.HeadType != wsLegacyHeadInit {
		return af, false, errors.New("invalid auth")
	}
	if len(raw) == 1 && raw["headtype"] != nil {
		typ2, data2, err := c.Read(ctx)
		if err != nil {
			return af, false, err
		}
		if typ2 != websocket.MessageText {
			return af, false, errors.New("legacy auth needs text frame after headtype 1100")
		}
		var body legacyInitBody
		if json.Unmarshal(data2, &body) != nil {
			return af, false, errors.New("invalid legacy auth body")
		}
		af = mapLegacyInitToAuth(&body)
		return af, true, validateAuthParams(&af)
	}
	var body legacyInitBody
	if json.Unmarshal(first, &body) != nil {
		return af, false, errors.New("invalid legacy auth body")
	}
	af = mapLegacyInitToAuth(&body)
	return af, true, validateAuthParams(&af)
}

// RegisterWS 注册 GET /asr/api/v1/stream（§6.2）。连续模式：会话内 VAD 切段 + 多段 2300，直至 1102 / 断开。
func RegisterWS(mux *http.ServeMux, a *app.Application) {
	mux.HandleFunc("/asr/api/v1/stream", func(w http.ResponseWriter, r *http.Request) {
		serveWS(a, w, r)
	})
}

func serveWS(a *app.Application, w http.ResponseWriter, r *http.Request) {
	log := a.Log
	if log == nil {
		log = slog.Default()
	}
	if a.EnginePool == nil {
		http.Error(w, "engine not ready", http.StatusServiceUnavailable)
		return
	}
	c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
	if err != nil {
		log.Warn("ws accept", "err", err)
		return
	}
	defer c.Close(websocket.StatusNormalClosure, "")
	ctx := r.Context()

	typ, authData, err := c.Read(ctx)
	if err != nil || typ != websocket.MessageText {
		log.Error("ws read auth error", "err", err, "typ", typ)
		_ = wsSendJSON(c, ctx, authResp{Code: 2101, Msg: "need json auth", HeadType: 2101})
		return
	}
	af, legacyProto, err := wsParseAuth(c, ctx, authData)
	if err != nil {
		log.Error("ws auth failed", "err", err)
		_ = wsSendJSON(c, ctx, authResp{Code: 2101, Msg: err.Error(), HeadType: 2101})
		return
	}
	if err := wsSendJSON(c, ctx, authResp{Code: 2100, Msg: "", HeadType: 2100}); err != nil {
		log.Error("ws send auth resp error", "err", err)
		return
	}

	mode := "continuous_chunk"
	if a.VADStreamPool != nil {
		mode = "continuous_vad"
	}
	proto := "compact"
	if legacyProto {
		proto = "legacy_head_data"
	}
	log.Info("ws authenticated", "mic", af.MicName, "streaming", mode, "ws_proto", proto)

	authAt := time.Now()
	var firstBinaryAt time.Time
	var lastBinaryAt time.Time

	flushMinSamples := wsFlushMinSamples(a.Config)
	forceCutSamples := wsForceCutSamples(a.Config)

	maxBufSamples := 16000 * 300 // 默认最多缓冲约 5min PCM，防止超长会话 OOM。
	if a.Config != nil {
		if d := a.Config.Stream.MaxBufferDuration.Duration(); d > 0 {
			n := int(d.Seconds()) * wsSampleRate
			if n > 0 {
				maxBufSamples = n
			}
		}
	}

	tasks := make(chan segmentTask, 32)
	var segWg sync.WaitGroup
	var sent atomic.Int32
	var firstSegEnqueued sync.Once
	segWg.Add(1)
	go func() {
		defer segWg.Done()
		runSegmentWorker(ctx, a, c, log, tasks, &sent)
	}()
	defer func() {
		close(tasks)
		segWg.Wait()
	}()

	buf := make([]float32, 0, 16000*15)
	absMS := 0
	var legacyUnexpectedText atomic.Int32 // 仅记录前几条，避免旧版客户端乱发文本帧时刷屏

	flush := func(forceFinal, bufferPressure bool) error {
		return streamFlush(ctx, a, c, log, &af, &buf, &absMS, tasks, forceFinal, bufferPressure, forceCutSamples, authAt, &firstSegEnqueued)
	}

	for {
		mt, data, err := c.Read(ctx)
		if err != nil {
			if err := flush(true, false); err != nil {
				log.Warn("ws stream final flush", "err", err)
			}
			break
		}
		if mt == websocket.MessageText {
			var sig struct {
				Type     int `json:"type"`
				HeadType int `json:"headtype"`
			}
			_ = json.Unmarshal(data, &sig)
			if legacyProto {
				if sig.HeadType == wsLegacyHeadAudio {
					continue
				}
				if sig.HeadType == wsLegacyHeadClose {
					if err := flush(true, false); err != nil {
						log.Warn("ws stream legacy close flush", "err", err)
					}
					break
				}
			}
			if sig.Type == wsEndStreamType {
				if err := flush(true, false); err != nil {
					log.Warn("ws stream end flush", "err", err)
				}
				break
			}
			// legacy：除 1300/1200 外，其余文本帧一律忽略；若误把 PCM 当文本发，会导致「很慢才有结果」（服务端收不到二进制）。
			if legacyProto {
				if n := legacyUnexpectedText.Add(1); n <= 3 {
					preview := data
					if len(preview) > 160 {
						preview = preview[:160]
					}
					log.Warn("ws legacy unexpected text frame ignored (PCM must be binary messages)",
						"n", n, "headtype", sig.HeadType, "type", sig.Type, "preview", string(preview))
				}
			}
			continue
		}
		if mt != websocket.MessageBinary {
			continue
		}
		now := time.Now()
		if firstBinaryAt.IsZero() {
			firstBinaryAt = now
			log.Info("ws first binary frame",
				"ms_after_auth", now.Sub(authAt).Milliseconds(),
				"bytes", len(data),
				"ws_proto", proto,
			)
		} else if !lastBinaryAt.IsZero() {
			gap := now.Sub(lastBinaryAt)
			if gap >= 1500*time.Millisecond {
				log.Info("ws binary inter-arrival gap (likely client send pacing or blocked read)",
					"gap_ms", gap.Milliseconds(),
					"buf_samples_before", len(buf),
					"ws_proto", proto,
				)
			}
		}
		lastBinaryAt = now

		f := pcm16LEToFloat(data)
		buf = append(buf, f...)
		if len(buf) > maxBufSamples {
			log.Warn("ws stream buffer pressure", "maxSamples", maxBufSamples, "len", len(buf))
			if err := flush(false, true); err != nil {
				log.Warn("ws stream pressure flush", "err", err)
				break
			}
			if len(buf) > maxBufSamples {
				drop := len(buf) - maxBufSamples/2
				if drop > 0 && drop < len(buf) {
					log.Warn("ws stream hard trim", "drop_samples", drop)
					absMS += drop * 1000 / wsSampleRate
					buf = buf[drop:]
				}
			}
		}
		if len(buf) >= flushMinSamples {
			if err := flush(false, false); err != nil {
				log.Warn("ws stream flush", "err", err)
				_ = wsSendJSON(c, ctx, ResultFrame{Code: 2301, Msg: err.Error(), Name: af.MicName, HeadType: 2301})
				return
			}
		}
	}

	if sent.Load() == 0 && len(buf) < wsMinASRSamples {
		_ = wsSendJSON(c, ctx, ResultFrame{Code: 2301, Msg: "no audio", Name: af.MicName, HeadType: 2301})
		return
	}
}

func streamFlush(
	ctx context.Context,
	a *app.Application,
	c *websocket.Conn,
	log *slog.Logger,
	af *AuthFrame,
	buf *[]float32,
	absMS *int,
	tasks chan<- segmentTask,
	forceFinal bool,
	bufferPressure bool,
	forceCutSamples int,
	authAt time.Time,
	firstSegEnqueued *sync.Once,
) error {
	pcm := *buf
	if len(pcm) < wsMinASRSamples && !forceFinal {
		return nil
	}
	if len(pcm) == 0 && forceFinal {
		return nil
	}

	hang := wsStreamHangover
	if forceFinal || bufferPressure {
		hang = 0
	}

	endMS := len(pcm) * 1000 / wsSampleRate
	cutoff := endMS - hang
	if cutoff < 0 {
		cutoff = 0
	}

	var segs []vad.Segment
	if a.VADStreamPool != nil {
		v, gerr := a.VADStreamPool.Get(ctx)
		if gerr != nil {
			if log != nil {
				log.Warn("ws stream vad pool", "err", gerr)
			}
			segs = vad.WholeUtterance(len(pcm), wsSampleRate)
		} else {
			defer a.VADStreamPool.Put(v)
			var err error
			segs, err = v.DetectSegments(ctx, pcm)
			if err != nil {
				if log != nil {
					log.Warn("ws stream vad", "err", err)
				}
				segs = vad.WholeUtterance(len(pcm), wsSampleRate)
			}
		}
	} else {
		chunkN := wsNoVADChunkSec * wsSampleRate
		if len(pcm) < chunkN && !forceFinal {
			return nil
		}
		n := chunkN
		if forceFinal || len(pcm) < chunkN {
			n = len(pcm)
		}
		segs = []vad.Segment{{StartMS: 0, EndMS: n * 1000 / wsSampleRate}}
	}

	// 仅 VAD 路径：整缓冲一条语音时 hangover 无法切句末，等停顿/更多音频或 forceFinal；固定秒切模式不受影响。
	if a.VADStreamPool != nil && !forceFinal && hang > 0 && len(segs) == 1 {
		s0 := segs[0]
		if s0.StartMS == 0 && s0.EndMS >= endMS-80 {
			// VAD 未形成句末时，按最大段长兜底强切，避免长句连续说话导致“几秒后才出字”。
			if len(pcm) < forceCutSamples {
				return nil
			}
			cutMS := forceCutSamples * 1000 / wsSampleRate
			segs = []vad.Segment{{StartMS: 0, EndMS: cutMS}}
			if log != nil {
				log.Debug("ws stream force cut", "cut_ms", cutMS, "buffer_ms", endMS)
			}
		}
	}

	enqueue := func(chunk []float32, beginAbs, endAbs int) error {
		cp := append([]float32(nil), chunk...)
		t := segmentTask{pcm: cp, beginAbs: beginAbs, endAbs: endAbs, micName: af.MicName}
		select {
		case tasks <- t:
			if firstSegEnqueued != nil && log != nil {
				firstSegEnqueued.Do(func() {
					log.Info("ws first segment enqueued",
						"ms_after_auth", time.Since(authAt).Milliseconds(),
						"pcm_ms", endAbs-beginAbs,
						"pcm_samples", len(cp),
					)
				})
			}
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	trimTo := 0
	for _, sg := range segs {
		if sg.EndMS > cutoff {
			break
		}
		chunk := vad.SlicePCM(pcm, wsSampleRate, sg)
		if len(chunk) < wsMinASRSamples {
			t := sg.EndMS * wsSampleRate / 1000
			if t > trimTo {
				trimTo = t
			}
			continue
		}
		// 防止客户端未开启麦克风却持续发送近零 PCM（会被 ASR 误识别成“没有”等字样并刷屏）。
		// 对每个候选语音段做一次能量门控：静音段直接丢弃但仍推进缓冲游标。
		if isSilentPCM(chunk) {
			t := sg.EndMS * wsSampleRate / 1000
			if t > trimTo {
				trimTo = t
			}
			continue
		}
		beginAbs := *absMS + sg.StartMS
		endAbs := *absMS + sg.EndMS
		if err := enqueue(chunk, beginAbs, endAbs); err != nil {
			return err
		}
		t := sg.EndMS * wsSampleRate / 1000
		if t > trimTo {
			trimTo = t
		}
	}
	if trimTo > len(pcm) {
		trimTo = len(pcm)
	}
	if trimTo > 0 {
		*absMS += trimTo * 1000 / wsSampleRate
		pcm = pcm[trimTo:]
		*buf = pcm
	}

	if forceFinal && len(*buf) >= wsMinASRSamples {
		tail := append([]float32(nil), (*buf)...)
		durMS := len(tail) * 1000 / wsSampleRate
		beginAbs := *absMS
		endAbs := *absMS + durMS
		if err := enqueue(tail, beginAbs, endAbs); err != nil {
			return err
		}
		*absMS += durMS
		*buf = (*buf)[:0]
	}
	return nil
}

func isSilentPCM(pcm []float32) bool {
	if len(pcm) == 0 {
		return true
	}
	var sum2 float64
	for _, v := range pcm {
		f := float64(v)
		sum2 += f * f
	}
	rms := math.Sqrt(sum2 / float64(len(pcm)))
	return rms < wsSilenceRMS
}

// runSegmentWorker 顺序处理切段：ASR/标点/规则 ITN 不阻塞 WebSocket 收包，便于说下一句时上句已出字。
func runSegmentWorker(ctx context.Context, a *app.Application, c *websocket.Conn, log *slog.Logger, tasks <-chan segmentTask, sent *atomic.Int32) {
	sentenceID := 0
	for t := range tasks {
		func() {
			getWait0 := time.Now()
			eng, err := a.EnginePool.Get(ctx)
			if log != nil {
				if w := time.Since(getWait0); w > 300*time.Millisecond {
					log.Info("ws segment blocked on engine pool (offline/parallel ASR may hold all engines; raise model.asr_pool_size or reduce load)",
						"wait_ms", w.Milliseconds(),
						"segment_pcm_ms", t.endAbs-t.beginAbs,
					)
				}
			}
			if err != nil {
				if log != nil {
					log.Warn("ws segment worker engine", "err", err)
				}
				_ = wsSendJSON(c, ctx, ResultFrame{Code: 2301, Msg: err.Error(), Name: t.micName, HeadType: 2301})
				return
			}
			defer a.EnginePool.Put(eng)
			infer0 := time.Now()
			text, err := eng.RecognizePCM(ctx, t.pcm)
			if log != nil {
				if inf := time.Since(infer0); inf > 600*time.Millisecond {
					log.Info("ws segment infer slow", "infer_ms", inf.Milliseconds(), "audio_ms", t.endAbs-t.beginAbs)
				}
			}
			if err != nil {
				if log != nil {
					log.Warn("ws segment worker recognize", "err", err)
				}
				_ = wsSendJSON(c, ctx, ResultFrame{Code: 2301, Msg: err.Error(), Name: t.micName, HeadType: 2301})
				return
			}
			text = strings.TrimSpace(text)
			if text != "" {
				if p := a.Punc; p != nil {
					text, err = p.AddPunctuation(ctx, text, "zh-cn")
					if err != nil {
						_ = wsSendJSON(c, ctx, ResultFrame{Code: 2301, Msg: err.Error(), Name: t.micName, HeadType: 2301})
						return
					}
					text = strings.TrimSpace(text)
				}
				text = applyRuleITN(a, text)
			}
			if text == "" {
				return
			}
			sentenceID++
			if log != nil {
				if segDur := t.endAbs - t.beginAbs; segDur > 12000 {
					log.Info("ws segment audio span", "audio_ms", segDur, "mic", t.micName)
				}
			}
			if err := wsSendJSON(c, ctx, ResultFrame{
				Code: 2300, Msg: "", Name: t.micName,
				SentenceID: sentenceID, StatusCode: 0,
				BeginTime: t.beginAbs, EndTime: t.endAbs,
				Text: text, Timespan: time.Now().UnixMilli(),
				HeadType: 2300,
			}); err != nil {
				if log != nil {
					log.Warn("ws segment worker send", "err", err)
				}
				return
			}
			sent.Store(int32(sentenceID))
		}()
	}
}

func applyRuleITN(a *app.Application, s string) string {
	if a == nil || a.RuleITN == nil {
		return s
	}
	return a.RuleITN.Normalize(s)
}

func pcm16LEToFloat(b []byte) []float32 {
	if len(b)%2 != 0 {
		b = b[:len(b)-1]
	}
	n := len(b) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		v := int16(binary.LittleEndian.Uint16(b[i*2:]))
		out[i] = float32(v) / 32768.0
	}
	return out
}

func wsSendJSON(c *websocket.Conn, ctx context.Context, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return c.Write(ctx, websocket.MessageText, b)
}
