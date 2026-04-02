package text

import (
	"context"
	"fmt"
	"log/slog"
	"sync"

	"funasr-go/internal/config"
)

// PuncRestorer CT-Transformer 标点；engine 为 nil 时直通。
type PuncRestorer struct {
	log *slog.Logger
	eng *PuncEngine
	mu  sync.Mutex // ONNX 推理非并发安全；WebSocket 与离线任务共享实例时串行化。
}

// NewPuncRestorer 加载标点 ONNX（需 ORT 已初始化）；失败或路径缺省时降级为直通。
func NewPuncRestorer(log *slog.Logger, cfg *config.Config, ortOK bool) (*PuncRestorer, error) {
	r := &PuncRestorer{log: log}
	if !ortOK || cfg == nil || cfg.Model.Punc.ONNX == "" {
		if log != nil {
			log.Info("punc restorer: stub pass-through (no onnx)")
		}
		return r, nil
	}
	eng, err := NewPuncEngine(log, cfg)
	if err != nil {
		if log != nil {
			log.Warn("punc restorer: engine load failed, pass-through", "err", err)
		}
		return r, nil
	}
	r.eng = eng
	return r, nil
}

// Close 释放 ONNX 会话。
func (p *PuncRestorer) Close() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.eng == nil {
		return nil
	}
	err := p.eng.Close()
	p.eng = nil
	return err
}

// AddPunctuation 在 ASR 文本上恢复标点。language 如 zh-cn、en-bpe（罕用）。
func (p *PuncRestorer) AddPunctuation(ctx context.Context, s, language string) (string, error) {
	if p == nil {
		return s, nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.eng == nil {
		if p.log != nil {
			p.log.Info("punc add (stub pass-through)", "in_len", len(s))
		}
		return s, nil
	}
	if language == "" {
		language = "zh-cn"
	}
	out, err := p.eng.AddPunctuation(ctx, language, s)
	if err != nil {
		return "", fmt.Errorf("punc: %w", err)
	}
	if p.log != nil {
		p.log.Debug("punc add ok", "in_len", len(s), "out_len", len(out))
	}
	return out, nil
}
