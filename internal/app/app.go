package app

import (
	"context"
	"log/slog"
	"runtime"

	"funasr-go/internal/config"
	"funasr-go/internal/dispatcher"
	"funasr-go/internal/engine"
	"funasr-go/internal/hotwords"
	"funasr-go/internal/metrics"
	"funasr-go/internal/offline"
	"funasr-go/internal/pipeline"
	"funasr-go/internal/text"
	"funasr-go/internal/vad"
)

const version = "0.1.0-dev"

// Application 进程级上下文。
type Application struct {
	ConfigPath        string
	Config            *config.Config
	Log               *slog.Logger
	ORTInitialized    bool
	ModelPathWarnings []string
	EnginePool        *engine.Pool
	// WSVAD 独立 ONNX 会话，仅供 WebSocket 连续识别使用，避免与离线 Pipeline 共用 VAD 并发 Run。
	WSVAD             *vad.FsmnVAD
	Punc              *text.PuncRestorer
	RuleITN           *text.RuleITN
	Store             *offline.Store
	Pipeline          *pipeline.Offline
	Disp              *dispatcher.Dispatcher
	Hotwords          *hotwords.Manager
	Metrics           *metrics.Registry

	workerCancel context.CancelFunc
}

// RegisterWorkerCancel 由 main 注入离线 worker 的 cancel。
func (a *Application) RegisterWorkerCancel(c context.CancelFunc) { a.workerCancel = c }

// StopWorkers 取消后台任务（例如离线队列 consumer）。
func (a *Application) StopWorkers() {
	if a.workerCancel != nil {
		a.workerCancel()
	}
}

// HealthStatus GET /health 载荷。
type HealthStatus struct {
	OK               bool     `json:"ok"`
	Version          string   `json:"version"`
	GoVersion        string   `json:"go_version"`
	ConfigPath       string   `json:"config_path"`
	ModelIssues      []string `json:"model_issues,omitempty"`
	ONNXRuntimeReady bool     `json:"onnx_runtime_initialized"`
	EnginePoolReady  bool     `json:"engine_pool_ready"`
	EnginePoolSize   int      `json:"engine_pool_size,omitempty"`
}

// HealthStatus 汇总运行状况。
func (a *Application) HealthStatus() HealthStatus {
	ok := a.ORTInitialized && len(a.ModelPathWarnings) == 0
	poolSize := 0
	poolReady := false
	if a.EnginePool != nil {
		poolSize = a.EnginePool.MaxSize()
		poolReady = poolSize > 0
		ok = ok && poolReady
	}
	return HealthStatus{
		OK:               ok,
		Version:          version,
		GoVersion:        runtime.Version(),
		ConfigPath:       a.ConfigPath,
		ModelIssues:      append([]string(nil), a.ModelPathWarnings...),
		ONNXRuntimeReady: a.ORTInitialized,
		EnginePoolReady:  poolReady,
		EnginePoolSize:   poolSize,
	}
}
