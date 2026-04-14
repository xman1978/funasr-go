package speaker

import (
	"context"
	"fmt"
	"log/slog"

	"funasr-go/internal/config"
	"funasr-go/internal/feature"
	"funasr-go/internal/respool"
)

// Service 每进程一个；每个离线转写任务使用 NewTaskAssigner 得到独立聚类状态。
type Service struct {
	log  *slog.Logger
	pool *respool.Pool[*Engine]
	th   float32
	ema  float64
	minN int
}

// NewService ort 未初始化或禁用时返回 nil。
func NewService(log *slog.Logger, cfg *config.Config, ortOK bool) (*Service, error) {
	if cfg == nil || !cfg.Model.Speaker.Enabled {
		return nil, nil
	}
	if !ortOK {
		if log != nil {
			log.Warn("speaker: skipped (onnx runtime not initialized)")
		}
		return nil, nil
	}
	if cfg.Model.Speaker.ONNX == "" {
		if log != nil {
			log.Warn("speaker: skipped (check model.speaker.onnx path)")
		}
		return nil, nil
	}

	th := float32(cfg.Model.Speaker.SimilarityThreshold)
	if th <= 0 || th > 1 {
		th = 0.72
	}
	ema := cfg.Model.Speaker.UpdateEMA
	if ema <= 0 || ema > 1 {
		ema = 0.65
	}
	minN, err := minPCMSamplesForSpeaker(cfg)
	if err != nil {
		return nil, err
	}

	n := cfg.Model.ResolvedSpeakerPoolSize()
	if n < 1 {
		n = 1
	}
	maxW := cfg.Model.ResolvedPoolWaitQueueMax()
	acq := cfg.Model.ResolvedPoolAcquireTimeout()
	destroy := func(e *Engine) {
		if e != nil {
			_ = e.Close()
		}
	}
	pool := respool.New[*Engine](log, "speaker", n, maxW, acq, destroy)
	if werr := pool.Warmup(n, func() (*Engine, error) {
		return NewEngine(log, cfg, ortOK)
	}); werr != nil {
		pool.Close()
		return nil, fmt.Errorf("speaker pool: %w", werr)
	}
	return &Service{log: log, pool: pool, th: th, ema: ema, minN: minN}, nil
}

func minPCMSamplesForSpeaker(cfg *config.Config) (int, error) {
	minMs := cfg.Model.Speaker.MinDurationMS
	if minMs <= 0 {
		minMs = 320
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
	sr := fe.SampleRate
	if sr <= 0 {
		sr = 16000
	}
	minN := minMs * sr / 1000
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
		return minN, err
	}
	if minN < fbk.MinSamples() {
		minN = fbk.MinSamples()
	}
	return minN, nil
}

// Close 释放池中 ONNX 会话。
func (s *Service) Close() error {
	if s == nil || s.pool == nil {
		return nil
	}
	s.pool.Close()
	s.pool = nil
	return nil
}

// NewTaskAssigner 新音频任务调用一次。
func (s *Service) NewTaskAssigner() *TaskAssigner {
	if s == nil {
		return nil
	}
	return &TaskAssigner{
		svc:   s,
		clu:   NewOnlineCluster(s.th, s.ema),
		minN:  s.minN,
		maxWN: 16000 * 8,
	}
}

// TaskAssigner 绑定单次 transcribe 任务。
type TaskAssigner struct {
	svc   *Service
	clu   *OnlineCluster
	minN  int
	maxWN int
}

// Label 返回 VprName（speaker01/speaker02…）；PCM 太短或失败时返回 ""。
func (a *TaskAssigner) Label(ctx context.Context, pcm []float32) string {
	if a == nil || a.svc == nil || a.svc.pool == nil || a.clu == nil || len(pcm) < a.minN {
		return ""
	}
	if a.maxWN > 0 && len(pcm) > a.maxWN {
		pcm = pcm[:a.maxWN]
	}
	eng, err := a.svc.pool.Get(ctx)
	if err != nil {
		return ""
	}
	defer a.svc.pool.Put(eng)
	emb, err := eng.Embed(ctx, pcm)
	if err != nil {
		return ""
	}
	return a.clu.Assign(emb)
}
