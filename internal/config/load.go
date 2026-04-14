package config

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"gopkg.in/yaml.v3"
)

func offlineSegConcSummary(c *Config) string {
	if c == nil {
		return ""
	}
	if c.Audio.OfflineSegmentConcurrency > 0 {
		return strconv.Itoa(c.Audio.OfflineSegmentConcurrency)
	}
	return strconv.Itoa(c.Audio.ResolvedOfflineSegmentConcurrency()) + " (default max(1, NumCPU/2))"
}

const EnvConfig = "ASR_CONFIG" // 兼容 FUNASR_GO_CONFIG
const EnvConfigAlt = "FUNASR_GO_CONFIG"

// Load 从 path 读取 YAML；path 为空时尝试环境变量与默认 ./config.yml。
func Load(path string) (*Config, string, error) {
	if path == "" {
		path = os.Getenv(EnvConfig)
		if path == "" {
			path = os.Getenv(EnvConfigAlt)
		}
		if path == "" {
			path = "config.yml"
		}
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", fmt.Errorf("read config %s: %w", path, err)
	}
	var cfg Config
	if err := yaml.Unmarshal(raw, &cfg); err != nil {
		return nil, path, fmt.Errorf("yaml decode: %w", err)
	}
	base := filepath.Dir(path)
	if err := cfg.ResolvePaths(base); err != nil {
		return nil, path, err
	}
	return &cfg, path, nil
}

// ResolvePaths 将相对路径转为基于配置文件目录的绝对路径，便于存在性检查与打开文件。
func (c *Config) ResolvePaths(configDir string) error {
	abs := func(p string) string {
		if p == "" || filepath.IsAbs(p) {
			return p
		}
		return filepath.Clean(filepath.Join(configDir, p))
	}
	c.Model.Paraformer.ONNX = abs(c.Model.Paraformer.ONNX)
	c.Model.Paraformer.Tokens = abs(c.Model.Paraformer.Tokens)
	c.Model.Paraformer.CMVN = abs(c.Model.Paraformer.CMVN)
	c.Model.Paraformer.ConfigYAML = abs(c.Model.Paraformer.ConfigYAML)
	c.Model.ParaformerOnline.EncoderONNX = abs(c.Model.ParaformerOnline.EncoderONNX)
	c.Model.ParaformerOnline.DecoderONNX = abs(c.Model.ParaformerOnline.DecoderONNX)
	c.Model.ParaformerOnline.Config = abs(c.Model.ParaformerOnline.Config)
	c.Model.ParaformerOnline.Tokens = abs(c.Model.ParaformerOnline.Tokens)
	c.Model.ParaformerOnline.CMVN = abs(c.Model.ParaformerOnline.CMVN)
	c.Model.VAD.ONNX = abs(c.Model.VAD.ONNX)
	c.Model.VAD.ConfigYAML = abs(c.Model.VAD.ConfigYAML)
	c.Model.VAD.CMVN = abs(c.Model.VAD.CMVN)
	c.Model.Punc.ONNX = abs(c.Model.Punc.ONNX)
	c.Model.Punc.Vocab = abs(c.Model.Punc.Vocab)
	c.Model.Punc.ConfigYAML = abs(c.Model.Punc.ConfigYAML)
	c.Model.Speaker.ONNX = abs(c.Model.Speaker.ONNX)
	c.Audio.DataDir = abs(c.Audio.DataDir)
	c.Audio.RawDir = abs(c.Audio.RawDir)       // compat
	c.Audio.OutputDir = abs(c.Audio.OutputDir) // compat
	c.Hotwords.File = abs(c.Hotwords.File)
	c.Log.FilePath = abs(c.Log.FilePath)
	return nil
}

// ConfigSummary 返回已解析的关键模型路径（用于日志/健康检查，不含敏感信息）。
func (c *Config) ConfigSummary() map[string]string {
	return map[string]string{
		"paraformer_onnx":             c.Model.Paraformer.ONNX,
		"vad_onnx":                    c.Model.VAD.ONNX,
		"punc_onnx":                   c.Model.Punc.ONNX,
		"speaker_onnx":                c.Model.Speaker.ONNX,
		"speaker_enabled":             strconv.FormatBool(c.Model.Speaker.Enabled),
		"offline_segment_concurrency": offlineSegConcSummary(c),
		"vad_pool_size":               strconv.Itoa(c.Model.ResolvedVadPoolSize()),
		"vad_stream_pool_size":        strconv.Itoa(c.Model.ResolvedVadStreamPoolSize()),
		"punc_pool_size":              strconv.Itoa(c.Model.ResolvedPuncPoolSize()),
		"speaker_pool_size":           strconv.Itoa(c.Model.ResolvedSpeakerPoolSize()),
		"pool_wait_queue_max":         strconv.Itoa(c.Model.ResolvedPoolWaitQueueMax()),
		"asr_pool_size":               strconv.Itoa(c.Model.EffectiveAsrPoolSize()),
	}
}

// CheckModelPathsExist 阶段 0：校验离线 Paraformer / VAD 权重等关键文件；目录类单独检查。
func (c *Config) CheckModelPathsExist() []string {
	var missing []string
	checkFile := func(label, p string) {
		if p == "" {
			return
		}
		st, err := os.Stat(p)
		if err != nil || st.IsDir() {
			missing = append(missing, fmt.Sprintf("%s: %s", label, p))
		}
	}
	checkFile("paraformer.onnx", c.Model.Paraformer.ONNX)
	checkFile("paraformer.tokens", c.Model.Paraformer.Tokens)
	checkFile("paraformer.cmvn", c.Model.Paraformer.CMVN)
	checkFile("paraformer.config_yaml", c.Model.Paraformer.ConfigYAML)
	checkFile("vad.onnx", c.Model.VAD.ONNX)
	if c.Model.Speaker.Enabled {
		if c.Model.Speaker.ONNX == "" {
			missing = append(missing, "speaker.enabled but speaker.onnx empty")
		} else {
			checkFile("speaker.onnx", c.Model.Speaker.ONNX)
		}
	}
	return missing
}
