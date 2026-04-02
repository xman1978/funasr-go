package dispatcher

import (
	"context"
	"fmt"
	"log/slog"
)

// Dispatcher 阶段 6：离线与实时资源隔离的占位实现（§4.8）。
type Dispatcher struct {
	log           *slog.Logger
	offlineSlots  chan struct{}
	realtimeSlots chan struct{}
}

// New 创建调度器；offlineParallel≤0 时默认为 2。
func New(log *slog.Logger, offlineParallel int) *Dispatcher {
	if offlineParallel <= 0 {
		offlineParallel = 2
	}
	return &Dispatcher{
		log:           log,
		offlineSlots:  make(chan struct{}, offlineParallel),
		realtimeSlots: make(chan struct{}, 32),
	}
}

// WithOfflineSlot 在离线并发槽内执行 job（阻塞直到拿到槽或 ctx 取消）。
func (d *Dispatcher) WithOfflineSlot(ctx context.Context, job func() error) error {
	select {
	case d.offlineSlots <- struct{}{}:
		defer func() { <-d.offlineSlots }()
		if d.log != nil {
			d.log.Debug("dispatcher: offline slot acquired")
		}
		return job()
	case <-ctx.Done():
		return fmt.Errorf("dispatcher: %w", ctx.Err())
	}
}

// WithRealtimeSlot WebSocket 等实时路径高优先级槽位（占位）。
func (d *Dispatcher) WithRealtimeSlot(ctx context.Context, job func() error) error {
	select {
	case d.realtimeSlots <- struct{}{}:
		defer func() { <-d.realtimeSlots }()
		if d.log != nil {
			d.log.Debug("dispatcher: realtime slot acquired")
		}
		return job()
	case <-ctx.Done():
		return ctx.Err()
	}
}
