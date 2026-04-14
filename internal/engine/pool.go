package engine

import (
	"context"
	"fmt"
	"log/slog"

	"funasr-go/internal/config"
	"funasr-go/internal/respool"
)

// Pool Paraformer ASR 引擎池（docs/pool.md）。
type Pool struct {
	log *slog.Logger
	cfg *config.Config
	p   *respool.Pool[*ASREngine]
}

// NewPool 创建池；容量为 model.EffectiveAsrPoolSize()；等待队列与超时见 model 池配置。
func NewPool(log *slog.Logger, cfg *config.Config) (*Pool, error) {
	if cfg == nil {
		return nil, fmt.Errorf("nil config")
	}
	size := cfg.Model.EffectiveAsrPoolSize()
	maxWait := cfg.Model.ResolvedPoolWaitQueueMax()
	acq := cfg.Model.ResolvedPoolAcquireTimeout()
	destroy := func(e *ASREngine) {
		if e != nil {
			_ = e.Close()
		}
	}
	return &Pool{
		log: log,
		cfg: cfg,
		p:   respool.New[*ASREngine](log, "asr", size, maxWait, acq, destroy),
	}, nil
}

// MaxSize 池容量。
func (p *Pool) MaxSize() int {
	if p == nil || p.p == nil {
		return 0
	}
	return p.p.MaxSize()
}

// Warmup 预创建 n 个引擎。
func (p *Pool) Warmup(n int) error {
	if p == nil || p.p == nil {
		return fmt.Errorf("engine pool not initialized")
	}
	if n > p.MaxSize() {
		n = p.MaxSize()
	}
	return p.p.Warmup(n, func() (*ASREngine, error) {
		return NewASREngine(p.log, p.cfg)
	})
}

// Get 借出引擎。
func (p *Pool) Get(ctx context.Context) (*ASREngine, error) {
	if p == nil || p.p == nil {
		return nil, fmt.Errorf("engine pool not initialized")
	}
	return p.p.Get(ctx)
}

// PutWithCheck 归还前占位自检；当前等同 Put。
func (p *Pool) PutWithCheck(e *ASREngine) {
	if p.log != nil {
		p.log.Debug("engine pool put with check (noop)")
	}
	p.Put(e)
}

// Put 归还引擎。
func (p *Pool) Put(e *ASREngine) {
	if p == nil || p.p == nil {
		if e != nil {
			_ = e.Close()
		}
		return
	}
	p.p.Put(e)
}

// Close 关闭池。
func (p *Pool) Close() {
	if p == nil || p.p == nil {
		return
	}
	p.p.Close()
	p.p = nil
}
