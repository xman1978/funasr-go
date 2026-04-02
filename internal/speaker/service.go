package speaker

import (
	"context"
	"log/slog"

	"funasr-go/internal/config"
)

// Service 每进程一个；每个离线转写任务使用 NewTaskAssigner 得到独立聚类状态。
type Service struct {
	log   *slog.Logger
	eng   *Engine
	th    float32
	ema   float64
	minN  int
}

// NewService ort 未初始化或禁用时返回 nil。
func NewService(log *slog.Logger, cfg *config.Config, ortOK bool) (*Service, error) {
	if cfg == nil || !cfg.Model.Speaker.Enabled {
		return nil, nil
	}
	eng, err := NewEngine(log, cfg, ortOK)
	if err != nil {
		return nil, err
	}
	if eng == nil {
		if log != nil {
			if !ortOK {
				log.Warn("speaker: skipped (onnx runtime not initialized)")
			} else {
				log.Warn("speaker: skipped (check model.speaker.onnx path)")
			}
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
	minMs := cfg.Model.Speaker.MinDurationMS
	if minMs <= 0 {
		minMs = 320
	}
	sr := cfg.Model.Feature.SampleRate
	if sr <= 0 {
		sr = 16000
	}
	if cfg.Model.Speaker.SampleRate > 0 {
		sr = cfg.Model.Speaker.SampleRate
	}
	minN := minMs * sr / 1000
	if minN < eng.fbank.MinSamples() {
		minN = eng.fbank.MinSamples()
	}
	return &Service{log: log, eng: eng, th: th, ema: ema, minN: minN}, nil
}

// Close 释放 ONNX。
func (s *Service) Close() error {
	if s == nil || s.eng == nil {
		return nil
	}
	return s.eng.Close()
}

// NewTaskAssigner 新音频任务调用一次。
func (s *Service) NewTaskAssigner() *TaskAssigner {
	if s == nil {
		return nil
	}
	return &TaskAssigner{
		eng:   s.eng,
		clu:   NewOnlineCluster(s.th, s.ema),
		minN:  s.minN,
		maxWN: 16000 * 8, // 过长块用前 8s 估计说话人，降低成本
	}
}

// TaskAssigner 绑定单次 transcribe 任务。
type TaskAssigner struct {
	eng   *Engine
	clu   *OnlineCluster
	minN  int
	maxWN int
}

// Label 返回 VprName（speaker01/speaker02…）；PCM 太短或失败时返回 ""。
func (a *TaskAssigner) Label(ctx context.Context, pcm []float32) string {
	if a == nil || a.eng == nil || a.clu == nil || len(pcm) < a.minN {
		return ""
	}
	if a.maxWN > 0 && len(pcm) > a.maxWN {
		pcm = pcm[:a.maxWN]
	}
	emb, err := a.eng.Embed(ctx, pcm)
	if err != nil {
		return ""
	}
	return a.clu.Assign(emb)
}
