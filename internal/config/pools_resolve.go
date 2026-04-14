package config

import (
	"runtime"
	"time"
)

// EffectiveAsrPoolSize 与 internal/engine.Pool 一致：asr_pool_size≤0 且未设置弃用 num_workers 时用 NumCPU（至少 1）。
func (m *ModelConfig) EffectiveAsrPoolSize() int {
	if m == nil {
		return 1
	}
	w := m.AsrPoolSize
	if w <= 0 {
		w = m.NumWorkers
	}
	if w <= 0 {
		w = runtime.NumCPU()
		if w < 1 {
			w = 1
		}
	}
	return w
}

// ResolvedVadPoolSize 离线 VAD 池大小；vad_pool_size 未设置时为 EffectiveAsrPoolSize。
func (m *ModelConfig) ResolvedVadPoolSize() int {
	if m == nil {
		return 1
	}
	if m.VadPoolSize > 0 {
		return m.VadPoolSize
	}
	return m.EffectiveAsrPoolSize()
}

// ResolvedVadStreamPoolSize 实时（WebSocket）VAD 池大小；未设置时与离线池或 EffectiveAsrPoolSize 对齐。
func (m *ModelConfig) ResolvedVadStreamPoolSize() int {
	if m == nil {
		return 1
	}
	if m.VadStreamPoolSize > 0 {
		return m.VadStreamPoolSize
	}
	if m.VadPoolSize > 0 {
		return m.VadPoolSize
	}
	return m.EffectiveAsrPoolSize()
}

// ResolvedPuncPoolSize 标点池大小。
func (m *ModelConfig) ResolvedPuncPoolSize() int {
	if m == nil {
		return 1
	}
	if m.PuncPoolSize > 0 {
		return m.PuncPoolSize
	}
	return m.EffectiveAsrPoolSize()
}

// ResolvedSpeakerPoolSize 说话人嵌入池大小；未设置时为 max(2, EffectiveAsrPoolSize/2)。
func (m *ModelConfig) ResolvedSpeakerPoolSize() int {
	if m == nil {
		return 2
	}
	if m.SpeakerPoolSize > 0 {
		return m.SpeakerPoolSize
	}
	n := m.EffectiveAsrPoolSize() / 2
	if n < 2 {
		n = 2
	}
	return n
}

// ResolvedPoolWaitQueueMax 池外等待 Get 的 goroutine 上限；0 表示默认 64（docs/pool.md）。
func (m *ModelConfig) ResolvedPoolWaitQueueMax() int {
	if m == nil {
		return 64
	}
	if m.PoolWaitQueueMax > 0 {
		return m.PoolWaitQueueMax
	}
	return 64
}

// ResolvedPoolAcquireTimeout 仅约束「等到槽位」的等待时间；0 表示默认 30s。
func (m *ModelConfig) ResolvedPoolAcquireTimeout() time.Duration {
	if m == nil {
		return 30 * time.Second
	}
	if m.PoolAcquireTimeout > 0 {
		return m.PoolAcquireTimeout.Duration()
	}
	return 30 * time.Second
}
