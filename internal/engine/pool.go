package engine

import (
	"context"
	"fmt"
	"log/slog"
	"runtime"
	"sync"

	"funasr-go/internal/config"
)

// Pool 简单的缓冲引擎池：Warmup 填满 channel，Get/Put 借还。
type Pool struct {
	log     *slog.Logger
	cfg     *config.Config
	ch      chan *ASREngine
	maxSize int
	mu      sync.Mutex
	closed  bool
}

// NewPool 创建池；maxSize 取自 model.num_workers，0 则 max(1, NumCPU)。
func NewPool(log *slog.Logger, cfg *config.Config) (*Pool, error) {
	max := cfg.Model.NumWorkers
	if max <= 0 {
		max = runtime.NumCPU()
		if max < 1 {
			max = 1
		}
	}
	return &Pool{
		log:     log,
		cfg:     cfg,
		ch:      make(chan *ASREngine, max),
		maxSize: max,
	}, nil
}

// MaxSize 池容量（健康检查）。
func (p *Pool) MaxSize() int { return p.maxSize }

// Warmup 预创建 n 个引擎；n 超过容量时截断。
func (p *Pool) Warmup(n int) error {
	if n > p.maxSize {
		n = p.maxSize
	}
	if p.log != nil {
		p.log.Info("engine pool warmup start", "target", n, "max", p.maxSize)
	}
	for i := 0; i < n; i++ {
		e, err := NewASREngine(p.log, p.cfg)
		if err != nil {
			return fmt.Errorf("warmup slot %d: %w", i, err)
		}
		p.ch <- e
		if p.log != nil {
			p.log.Info("engine pool warmup slot ready", "index", i+1, "of", n)
		}
	}
	return nil
}

// Get 从池中取引擎。
func (p *Pool) Get(ctx context.Context) (*ASREngine, error) {
	select {
	case e := <-p.ch:
		if e == nil {
			return nil, fmt.Errorf("pool closed")
		}
		if p.log != nil {
			p.log.Debug("engine pool get")
		}
		return e, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// PutWithCheck 阶段 6 占位：将来在归还前做轻量推理自检；当前等同 Put。
func (p *Pool) PutWithCheck(e *ASREngine) {
	if p.log != nil {
		p.log.Debug("engine pool put with check (noop)")
	}
	p.Put(e)
}

// Put 归还引擎；若池已关闭则销毁实例。
func (p *Pool) Put(e *ASREngine) {
	if e == nil {
		return
	}
	p.mu.Lock()
	done := p.closed
	p.mu.Unlock()
	if done {
		_ = e.Close()
		return
	}
	select {
	case p.ch <- e:
		if p.log != nil {
			p.log.Debug("engine pool put")
		}
	default:
		_ = e.Close()
	}
}

// Close 关闭池并释放所有引擎。
func (p *Pool) Close() {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	p.mu.Unlock()
	close(p.ch)
	for e := range p.ch {
		if e != nil {
			_ = e.Close()
		}
	}
}
