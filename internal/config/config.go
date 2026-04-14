package config

import (
	"path/filepath"
	"runtime"
)

// Config 与 docs/asr-design.md §7 对齐；部分路径字段在加载后由 Resolve 写为绝对路径。
type Config struct {
	Server   ServerConfig   `yaml:"server"`
	Model    ModelConfig    `yaml:"model"`
	Audio    AudioConfig    `yaml:"audio"`
	Stream   StreamConfig   `yaml:"stream"`
	VAD      VADConfigYAML  `yaml:"vad"`
	Hotwords HotwordsConfig `yaml:"hotwords"`
	Log      LogConfig      `yaml:"log"`
	Metrics  MetricsConfig  `yaml:"metrics"`
}

type ServerConfig struct {
	Host           string    `yaml:"host"`
	Port           int       `yaml:"port"`
	EnableTestPage bool      `yaml:"enable_test_page"`
	ReadTimeout    Duration  `yaml:"read_timeout"`
	WriteTimeout   Duration  `yaml:"write_timeout"`
	IdleTimeout    Duration  `yaml:"idle_timeout"`
	MaxConnections int       `yaml:"max_connections"`
	TLS            TLSConfig `yaml:"tls"`
}

type TLSConfig struct {
	Enabled  bool   `yaml:"enabled"`
	CertFile string `yaml:"cert_file"`
	KeyFile  string `yaml:"key_file"`
}

type ModelConfig struct {
	Paraformer        ParaformerPaths       `yaml:"paraformer"`
	ParaformerOnline  ParaformerOnlinePaths `yaml:"paraformer_online"`
	VAD               VADModelPaths         `yaml:"vad"`
	Punc              PuncModelPaths        `yaml:"punc"`
	RuleITN           RuleITNConfig         `yaml:"rule_itn"`
	Speaker           SpeakerModelPaths     `yaml:"speaker"`
	// AsrPoolSize Paraformer 引擎池容量（docs/pool.md）；0 或未设置时见 EffectiveAsrPoolSize。
	AsrPoolSize int `yaml:"asr_pool_size"`
	// NumWorkers 已弃用，请使用 asr_pool_size；仍为解析旧 config保留。
	NumWorkers int `yaml:"num_workers"`
	ExecutionProvider string                `yaml:"execution_provider"`
	IntraOpThreads    int                   `yaml:"intra_op_threads"`
	InterOpThreads    int                   `yaml:"inter_op_threads"`
	Feature           FeatureConfig         `yaml:"feature"`

	// 推理资源池（docs/pool.md）。0 表示由 Resolved* 使用与 asr_pool_size 相关的默认规则。
	VadPoolSize        int      `yaml:"vad_pool_size"`
	VadStreamPoolSize  int      `yaml:"vad_stream_pool_size"`
	PuncPoolSize       int      `yaml:"punc_pool_size"`
	SpeakerPoolSize    int      `yaml:"speaker_pool_size"`
	PoolAcquireTimeout Duration `yaml:"pool_acquire_timeout"`
	PoolWaitQueueMax   int      `yaml:"pool_wait_queue_max"`
}

type ParaformerPaths struct {
	ONNX       string `yaml:"onnx"`
	Tokens     string `yaml:"tokens"`
	CMVN       string `yaml:"cmvn"`
	ConfigYAML string `yaml:"config_yaml"` // 含 frontend_conf.lfr_m / lfr_n
}

type ParaformerOnlinePaths struct {
	EncoderONNX string `yaml:"encoder_onnx"`
	DecoderONNX string `yaml:"decoder_onnx"`
	Config      string `yaml:"config"`
	Tokens      string `yaml:"tokens"`
	CMVN        string `yaml:"cmvn"`
	FrameChunk  []int  `yaml:"frame_chunk"`
}

type VADModelPaths struct {
	ONNX       string `yaml:"onnx"`
	ConfigYAML string `yaml:"config_yaml"`
	CMVN       string `yaml:"cmvn"`
}

type PuncModelPaths struct {
	ONNX       string `yaml:"onnx"`
	Vocab      string `yaml:"vocab"`
	ConfigYAML string `yaml:"config_yaml"` // 含 model_conf.punc_list；空则与 onnx 同目录下 config.yaml
}

// RuleITNConfig 规则引擎逆文本规范化（数字/日期/金额/小数/电话），见 internal/text.RuleITN。
type RuleITNConfig struct {
	Disabled       bool `yaml:"disabled"`
	PhoneMinDigits int  `yaml:"phone_min_digits"`
}

// SpeakerModelPaths 说话人区分（声纹嵌入 + 在线聚类），对齐 AsrText.vprName。
type SpeakerModelPaths struct {
	Enabled bool   `yaml:"enabled"`
	ONNX    string `yaml:"onnx"`
	// SimilarityThreshold 余弦相似度阈值（同一人），默认 0.72。
	SimilarityThreshold float64 `yaml:"similarity_threshold"`
	// UpdateEMA 匹配后质心更新对新向量的权重（0~1），默认 0.65。
	UpdateEMA float64 `yaml:"update_ema"`
	// MinDurationMS 参与聚类的最短片段时长；低于则本段 vprName 为空。
	MinDurationMS int `yaml:"min_duration_ms"`
	// 以下非零时覆盖 model.feature，以匹配 CAM++/ECAPA ONNX 训练配置。
	SampleRate    int `yaml:"sample_rate"`
	NumMels       int `yaml:"num_mels"`
	FrameLengthMs int `yaml:"frame_length_ms"`
	FrameShiftMs  int `yaml:"frame_shift_ms"`
	FFTSize       int `yaml:"fft_size"`
}

type FeatureConfig struct {
	SampleRate    int     `yaml:"sample_rate"`
	NumMels       int     `yaml:"num_mels"`
	FrameLengthMs int     `yaml:"frame_length_ms"`
	FrameShiftMs  int     `yaml:"frame_shift_ms"`
	FFTSize       int     `yaml:"fft_size"`
	FMin          float64 `yaml:"fmin"`
	FMax          float64 `yaml:"fmax"`
	Preemph       float64 `yaml:"preemph"`
	Window        string  `yaml:"window"`
}

type AudioConfig struct {
	// DataDir 离线转写数据落盘根目录（例如 data/）。
	// 上传原始文件固定落到 data_dir/raw；FFmpeg 转换后的 16k PCM 固定落到 data_dir/output。
	DataDir string `yaml:"data_dir"`
	// RawDir 离线转写上传的原始文件保存目录（例如 data/raw）。
	RawDir string `yaml:"raw_dir"`
	// OutputDir 对需要 FFmpeg 的格式，转换后的 16kHz mono s16le PCM 文件输出目录（例如 data/output）。
	OutputDir        string       `yaml:"output_dir"`
	MaxDuration      Duration     `yaml:"max_duration"`
	MaxFileSize      int64        `yaml:"max_file_size"`
	SupportedFormats []string     `yaml:"supported_formats"`
	DefaultFormat    string       `yaml:"default_format"`
	FFmpeg           FFmpegConfig `yaml:"ffmpeg"`
	// OfflineASRChunkSec 单次 Paraformer 推理最长 PCM（按秒）；VAD 段更长时在段内再切块拼接。默认 120。
	OfflineASRChunkSec int `yaml:"offline_asr_chunk_sec"`
	// OfflineTaskTimeout 离线转写单任务 context 上限（如 120m）；0 表示 3h。
	OfflineTaskTimeout Duration `yaml:"offline_task_timeout"`
	// OfflineSegmentConcurrency 离线 VAD 切段后并行 ASR 的并发上限（goroutine 数）；0 表示 max(1, CPU核数/2)。
	OfflineSegmentConcurrency int `yaml:"offline_segment_concurrency"`
}

func (a *AudioConfig) RawStoreDir() string {
	if a == nil {
		return ""
	}
	if a.DataDir != "" {
		return filepath.Join(a.DataDir, "raw")
	}
	return a.RawDir
}

func (a *AudioConfig) OutputStoreDir() string {
	if a == nil {
		return ""
	}
	if a.DataDir != "" {
		return filepath.Join(a.DataDir, "output")
	}
	return a.OutputDir
}

// ResolvedOfflineSegmentConcurrency 返回离线切段并行度；配置为 0 或未设置时用 max(1, runtime.NumCPU()/2)。
func (a *AudioConfig) ResolvedOfflineSegmentConcurrency() int {
	n := runtime.NumCPU() / 2
	if n < 1 {
		n = 1
	}
	if a != nil && a.OfflineSegmentConcurrency > 0 {
		return a.OfflineSegmentConcurrency
	}
	return n
}

type FFmpegConfig struct {
	Enabled bool     `yaml:"enabled"`
	Binary  string   `yaml:"binary"`
	Timeout Duration `yaml:"timeout"`
}

type StreamConfig struct {
	ChunkSize         int      `yaml:"chunk_size"`
	SilenceTimeout    Duration `yaml:"silence_timeout"`
	MaxSpeechDuration Duration `yaml:"max_speech_duration"`
	MaxBufferDuration Duration `yaml:"max_buffer_duration"`
	PartialInterval   Duration `yaml:"partial_interval"`
	MaxSessions       int      `yaml:"max_sessions"`
	// VADMaxSegmentMS 实时流中单段语音最长毫秒（覆盖模型 config 默认 20000，避免约 20s 才强制切段）。0 表示用代码默认 8000。
	VADMaxSegmentMS int `yaml:"vad_max_segment_ms"`
	// VADTrailingSilenceMS 句尾需累计的连续静音毫秒（与 speech_to_sil 配合映射到 max_end_silence）。0 表示默认 1200（约说完 1～2s 内封段）。
	VADTrailingSilenceMS int `yaml:"vad_trailing_silence_ms"`
	// FlushMinMs WebSocket 连续识别：PCM 缓冲达到至少此毫秒数即尝试 VAD+切段（异步 ASR）。默认 400；过小会增加 VAD 调用频率。
	FlushMinMs int `yaml:"flush_min_ms"`
}

type VADConfigYAML struct {
	Threshold    float64 `yaml:"threshold"`
	MinSpeechMs  int     `yaml:"min_speech_ms"`
	MinSilenceMs int     `yaml:"min_silence_ms"`
	MaxSpeechMs  int     `yaml:"max_speech_ms"`
}

type HotwordsConfig struct {
	Enabled          bool     `yaml:"enabled"`
	File             string   `yaml:"file"`
	ReloadInterval   Duration `yaml:"reload_interval"`
	MergeWithRequest bool     `yaml:"merge_with_request"`
	MaxExtraWords    int      `yaml:"max_extra_words"`
	MaxTotalChars    int      `yaml:"max_total_chars"`
}

type LogConfig struct {
	Level    string `yaml:"level"`
	Format   string `yaml:"format"` // json | text
	Output   string `yaml:"output"` // stdout | file
	FilePath string `yaml:"file_path"`
}

type MetricsConfig struct {
	Enabled bool   `yaml:"enabled"`
	Port    int    `yaml:"port"`
	Path    string `yaml:"path"`
}
