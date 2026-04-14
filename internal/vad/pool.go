package vad

import (
	"fmt"
	"log/slog"

	"funasr-go/internal/config"
	"funasr-go/internal/respool"
)

// FsmnVADPool FSMN VAD 会话池（docs/pool.md）。
type FsmnVADPool = respool.Pool[*FsmnVAD]

// NewOfflinePool 离线 FSMN VAD 池（独立 ONNX 会话）；模型未配置或 ORT 未就绪时返回 (nil, nil)。
func NewOfflinePool(log *slog.Logger, cfg *config.Config, ortOK bool) (*FsmnVADPool, error) {
	return newFsmnPool(log, cfg, ortOK, false, cfg.Model.ResolvedVadPoolSize(), "vad_offline")
}

// NewStreamPool WebSocket 流式 VAD 池（ApplyStreamVADYAML）；未配置时返回 (nil, nil)。
func NewStreamPool(log *slog.Logger, cfg *config.Config, ortOK bool) (*FsmnVADPool, error) {
	return newFsmnPool(log, cfg, ortOK, true, cfg.Model.ResolvedVadStreamPoolSize(), "vad_stream")
}

func newFsmnPool(log *slog.Logger, cfg *config.Config, ortOK bool, stream bool, size int, name string) (*FsmnVADPool, error) {
	if !ortOK || cfg == nil || cfg.Model.VAD.ONNX == "" {
		return nil, nil
	}
	if size < 1 {
		size = 1
	}
	maxW := cfg.Model.ResolvedPoolWaitQueueMax()
	acq := cfg.Model.ResolvedPoolAcquireTimeout()
	destroy := func(v *FsmnVAD) {
		if v != nil {
			_ = v.Close()
		}
	}
	p := respool.New[*FsmnVAD](log, name, size, maxW, acq, destroy)
	factory := func() (*FsmnVAD, error) {
		var v *FsmnVAD
		var err error
		if stream {
			v, err = NewFsmnVADStream(log, cfg, true)
		} else {
			v, err = NewFsmnVAD(log, cfg, true)
		}
		if err != nil {
			return nil, err
		}
		if v == nil {
			return nil, fmt.Errorf("%s: vad model not loaded", name)
		}
		return v, nil
	}
	if err := p.Warmup(size, factory); err != nil {
		p.Close()
		return nil, err
	}
	return p, nil
}
