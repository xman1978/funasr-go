package text

import (
	"context"
	"fmt"
	"log/slog"

	"funasr-go/internal/config"
	"funasr-go/internal/respool"
)

// PuncRestorer CT-Transformer 标点；pool 为 nil 时直通。
type PuncRestorer struct {
	log  *slog.Logger
	pool *respool.Pool[*PuncEngine]
}

// NewPuncRestorer 加载标点 ONNX 池（需 ORT 已初始化）；失败或路径缺省时降级为直通（pool==nil）。
func NewPuncRestorer(log *slog.Logger, cfg *config.Config, ortOK bool) (*PuncRestorer, error) {
	r := &PuncRestorer{log: log}
	if !ortOK || cfg == nil || cfg.Model.Punc.ONNX == "" {
		if log != nil {
			log.Info("punc restorer: stub pass-through (no onnx)")
		}
		return r, nil
	}
	n := cfg.Model.ResolvedPuncPoolSize()
	if n < 1 {
		n = 1
	}
	maxW := cfg.Model.ResolvedPoolWaitQueueMax()
	acq := cfg.Model.ResolvedPoolAcquireTimeout()
	destroy := func(e *PuncEngine) {
		if e != nil {
			_ = e.Close()
		}
	}
	pool := respool.New[*PuncEngine](log, "punc", n, maxW, acq, destroy)
	if err := pool.Warmup(n, func() (*PuncEngine, error) {
		return NewPuncEngine(log, cfg)
	}); err != nil {
		pool.Close()
		if log != nil {
			log.Warn("punc restorer: pool warmup failed, pass-through", "err", err)
		}
		return r, nil
	}
	r.pool = pool
	return r, nil
}

// Close 释放池中 ONNX 会话。
func (p *PuncRestorer) Close() error {
	if p == nil || p.pool == nil {
		return nil
	}
	p.pool.Close()
	p.pool = nil
	return nil
}

// AddPunctuation 在 ASR 文本上恢复标点。language 如 zh-cn、en-bpe（罕用）。
func (p *PuncRestorer) AddPunctuation(ctx context.Context, s, language string) (string, error) {
	if p == nil {
		return s, nil
	}
	if p.pool == nil {
		if p.log != nil {
			p.log.Info("punc add (stub pass-through)", "in_len", len(s))
		}
		return s, nil
	}
	eng, err := p.pool.Get(ctx)
	if err != nil {
		return "", fmt.Errorf("punc: %w", err)
	}
	defer p.pool.Put(eng)
	if language == "" {
		language = "zh-cn"
	}
	out, err := eng.AddPunctuation(ctx, language, s)
	if err != nil {
		return "", fmt.Errorf("punc: %w", err)
	}
	if p.log != nil {
		p.log.Debug("punc add ok", "in_len", len(s), "out_len", len(out))
	}
	return out, nil
}
