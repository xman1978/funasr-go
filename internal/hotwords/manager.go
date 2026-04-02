package hotwords

import (
	"log/slog"
	"os"
	"strings"
	"sync"
	"time"

	"funasr-go/internal/config"
)

// Manager 热词文件 + 请求扩展（§4.9）；当前合并结果为日志记录，ASR 内真实融合待阶段 6+。
type Manager struct {
	log  *slog.Logger
	cfg  *config.HotwordsConfig
	mu   sync.RWMutex
	file []string
}

func NewManager(log *slog.Logger, cfg *config.HotwordsConfig) *Manager {
	return &Manager{log: log, cfg: cfg}
}

// ReloadFromFile 读取文件（若存在）。
func (m *Manager) ReloadFromFile() error {
	if m.cfg.File == "" {
		return nil
	}
	raw, err := os.ReadFile(m.cfg.File)
	if err != nil {
		if m.log != nil {
			m.log.Warn("hotwords file missing", "path", m.cfg.File, "err", err)
		}
		return err
	}
	lines := strings.Split(string(raw), "\n")
	var words []string
	for _, ln := range lines {
		ln = strings.TrimSpace(ln)
		if ln == "" || strings.HasPrefix(ln, "#") {
			continue
		}
		words = append(words, ln)
	}
	m.mu.Lock()
	m.file = words
	m.mu.Unlock()
	if m.log != nil {
		m.log.Info("hotwords reloaded", "path", m.cfg.File, "count", len(words))
	}
	return nil
}

// Merge 将请求体中的逗号分隔词与文件基线合并（截断在 max_extra / max_chars）。
func (m *Manager) Merge(requestExtra string) string {
	if !m.cfg.MergeWithRequest {
		m.mu.RLock()
		defer m.mu.RUnlock()
		return strings.Join(m.file, ",")
	}
	base := m.snapshotFile()
	parts := append([]string{}, base...)
	added := 0
	for _, p := range strings.Split(requestExtra, ",") {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if m.cfg.MaxExtraWords > 0 && added >= m.cfg.MaxExtraWords {
			break
		}
		parts = append(parts, p)
		added++
	}
	s := strings.Join(parts, ",")
	if m.cfg.MaxTotalChars > 0 && len(s) > m.cfg.MaxTotalChars {
		s = s[:m.cfg.MaxTotalChars]
	}
	if m.log != nil {
		m.log.Debug("hotwords merge", "out_len", len(s))
	}
	return s
}

func (m *Manager) snapshotFile() []string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return append([]string(nil), m.file...)
}

// RunReloadLoop 按 reload_interval 周期重载（goroutine）。
func (m *Manager) RunReloadLoop(done <-chan struct{}) {
	interval := m.cfg.ReloadInterval.Duration()
	if interval <= 0 {
		interval = 60 * time.Second
	}
	_ = m.ReloadFromFile()
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-done:
			return
		case <-t.C:
			_ = m.ReloadFromFile()
		}
	}
}
