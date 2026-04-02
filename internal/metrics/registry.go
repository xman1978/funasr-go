package metrics

import (
	"fmt"
	"net/http"
	"sync/atomic"
)

// Registry 轻量指标（§metrics）；无 Prometheus 依赖时用手写 text。
type Registry struct {
	OfflineQueueDepth  atomic.Int64
	RecognizeTotalMs   atomic.Int64
	RecognizeCallCount atomic.Int64
}

func NewRegistry() *Registry {
	return &Registry{}
}

func (r *Registry) Handler() http.HandlerFunc {
	return func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		c := r.RecognizeCallCount.Load()
		ms := r.RecognizeTotalMs.Load()
		avg := int64(0)
		if c > 0 {
			avg = ms / c
		}
		_, _ = fmt.Fprintf(w, "offline_queue_depth %d\n", r.OfflineQueueDepth.Load())
		_, _ = fmt.Fprintf(w, "recognize_calls_total %d\n", c)
		_, _ = fmt.Fprintf(w, "recognize_latency_ms_total %d\n", ms)
		_, _ = fmt.Fprintf(w, "recognize_latency_ms_avg %d\n", avg)
	}
}
