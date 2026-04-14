// Package respool 提供带等待队列上限与获取超时的泛型资源池（ONNX 会话借还）。
package respool

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"time"
)

var (
	// ErrPoolClosed 池已关闭。
	ErrPoolClosed = errors.New("respool: closed")
	// ErrPoolSaturated 等待 Get 的 goroutine 已达 pool_wait_queue_max。
	ErrPoolSaturated = errors.New("respool: wait queue saturated")
)

// Pool 有界容量 + 有界等待者；destroy 在关闭或丢弃对象时调用（如 *Engine Close）。
type Pool[T any] struct {
	log            *slog.Logger
	name           string
	ch             chan T
	waitPerm       chan struct{}
	acquireTimeout time.Duration
	destroy        func(T)
	mu             sync.Mutex
	closed         bool
	maxSize        int
}

// New 创建池；size 为槽位数；maxWaiters 为可同时排队等待槽位的 goroutine 上限（≤0 时用 64）；acquireTimeout≤0 表示仅用 ctx 控制等待。
func New[T any](log *slog.Logger, name string, size, maxWaiters int, acquireTimeout time.Duration, destroy func(T)) *Pool[T] {
	if size < 1 {
		size = 1
	}
	if maxWaiters < 1 {
		maxWaiters = 64
	}
	if destroy == nil {
		destroy = func(T) {}
	}
	return &Pool[T]{
		log:            log,
		name:           name,
		ch:             make(chan T, size),
		waitPerm:       make(chan struct{}, maxWaiters),
		acquireTimeout: acquireTimeout,
		destroy:        destroy,
		maxSize:        size,
	}
}

// MaxSize 池容量。
func (p *Pool[T]) MaxSize() int {
	if p == nil {
		return 0
	}
	return p.maxSize
}

// Warmup 预创建 n 个对象放入池中；n 超过容量时截断。
func (p *Pool[T]) Warmup(n int, factory func() (T, error)) error {
	if p == nil {
		return fmt.Errorf("respool: nil pool")
	}
	if n > p.maxSize {
		n = p.maxSize
	}
	if p.log != nil {
		p.log.Info("respool warmup", "name", p.name, "target", n, "max", p.maxSize)
	}
	for i := 0; i < n; i++ {
		x, err := factory()
		if err != nil {
			return fmt.Errorf("respool warmup %s slot %d: %w", p.name, i, err)
		}
		select {
		case p.ch <- x:
			if p.log != nil {
				p.log.Info("respool warmup slot", "name", p.name, "index", i+1, "of", n)
			}
		default:
			p.destroy(x)
			return fmt.Errorf("respool warmup %s: channel full", p.name)
		}
	}
	return nil
}

// Get 借出对象；ctx 取消或 acquire超时则返回错误并释放等待名额。
func (p *Pool[T]) Get(ctx context.Context) (T, error) {
	var zero T
	if p == nil {
		return zero, fmt.Errorf("respool: nil pool")
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return zero, ErrPoolClosed
	}
	p.mu.Unlock()

	select {
	case p.waitPerm <- struct{}{}:
	default:
		return zero, ErrPoolSaturated
	}
	defer func() { <-p.waitPerm }()

	waitCtx := ctx
	if p.acquireTimeout > 0 {
		var cancel context.CancelFunc
		waitCtx, cancel = context.WithTimeout(ctx, p.acquireTimeout)
		defer cancel()
	}

	select {
	case x, ok := <-p.ch:
		if !ok {
			return zero, ErrPoolClosed
		}
		if p.log != nil {
			p.log.Debug("respool get", "name", p.name)
		}
		return x, nil
	case <-waitCtx.Done():
		return zero, waitCtx.Err()
	}
}

// Put 归还对象；池已关闭或队列满则 destroy。
func (p *Pool[T]) Put(x T) {
	if p == nil {
		return
	}
	p.mu.Lock()
	done := p.closed
	p.mu.Unlock()
	if done {
		p.destroy(x)
		return
	}
	select {
	case p.ch <- x:
		if p.log != nil {
			p.log.Debug("respool put", "name", p.name)
		}
	default:
		p.destroy(x)
	}
}

// Close 关闭池并销毁所有剩余对象。
func (p *Pool[T]) Close() {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	p.mu.Unlock()
	close(p.ch)
	for x := range p.ch {
		p.destroy(x)
	}
}
