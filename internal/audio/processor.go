package audio

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"funasr-go/internal/config"
)

var (
	ErrUnsupportedFormat = errors.New("unsupported audio format")
	ErrAudioTooLarge     = errors.New("audio file too large")
	ErrAudioTooLong      = errors.New("audio duration exceeds limit")
	ErrAudioDecodeFailed = errors.New("audio decode failed")
)

// Processor 解码与重采样，对齐 design §4.3。
type Processor struct {
	log *slog.Logger
	cfg *config.AudioConfig
}

func NewProcessor(log *slog.Logger, cfg *config.AudioConfig) *Processor {
	return &Processor{log: log, cfg: cfg}
}

// Info 解码后的元信息。
type Info struct {
	SampleRate    int
	Channels      int
	BitsPerSample int
	Format        string
	Samples       int
}

// Decode 按格式关键字解码为 16kHz mono float32 [-1,1]。
// 注意：MP4/M4A 等容器若通过内存+stdin 喂给 FFmpeg，常常无法 seek，moov 在文件末尾时会得到极短或空 PCM；
// 离线转写请优先使用 DecodeFile。
func (p *Processor) Decode(data []byte, format string) ([]float32, *Info, error) {
	if int64(len(data)) > p.cfg.MaxFileSize {
		return nil, nil, ErrAudioTooLarge
	}
	switch format {
	case "wav":
		return p.decodeWAV(data)
	case "pcm":
		return decodeRawPCM16LEMono(data, 16000)
	default:
		if p.cfg.FFmpeg.Enabled {
			pcm, err := p.decodeViaFFmpeg(context.Background(), data, format)
			if err != nil {
				return nil, nil, err
			}
			dur := time.Duration(float64(len(pcm)) / float64(16000) * float64(time.Second))
			if dur > p.cfg.MaxDuration.Duration() {
				return nil, nil, ErrAudioTooLong
			}
			return pcm, &Info{SampleRate: 16000, Channels: 1, BitsPerSample: 16, Format: "pcm", Samples: len(pcm)}, nil
		}
		return nil, nil, fmt.Errorf("%w: %s", ErrUnsupportedFormat, format)
	}
}

// DecodeFile 从磁盘路径解码。FFmpeg 走「-i 文件路径」以对 MP4/MKV 等需随机读索引的容器正确解析整段音频；
// 视频容器仅抽取第一条音轨（-vn 禁用视频输出）。
func (p *Processor) DecodeFile(path string, format string) ([]float32, *Info, error) {
	format = strings.ToLower(format)
	switch format {
	case "wav", "pcm":
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, nil, err
		}
		return p.Decode(data, format)
	default:
		if !p.cfg.FFmpeg.Enabled {
			return nil, nil, fmt.Errorf("%w: %s", ErrUnsupportedFormat, format)
		}
		st, err := os.Stat(path)
		if err != nil {
			return nil, nil, err
		}
		if st.Size() > p.cfg.MaxFileSize {
			return nil, nil, ErrAudioTooLarge
		}
		pcm, err := p.decodeFFmpegFromPath(context.Background(), path, format)
		if err != nil {
			return nil, nil, err
		}
		dur := time.Duration(float64(len(pcm)) / float64(16000) * float64(time.Second))
		if dur > p.cfg.MaxDuration.Duration() {
			return nil, nil, ErrAudioTooLong
		}
		return pcm, &Info{SampleRate: 16000, Channels: 1, BitsPerSample: 16, Format: "pcm", Samples: len(pcm)}, nil
	}
}

func (p *Processor) decodeWAV(data []byte) ([]float32, *Info, error) {
	pcm, info, err := parseWAV(data)
	if err != nil {
		return nil, nil, err
	}
	if info.Channels > 1 {
		pcm = toMono(pcm, info.Channels)
		info.Channels = 1
	}
	if info.SampleRate != 16000 {
		if p.log != nil {
			p.log.Info("audio resample", "from_hz", info.SampleRate, "to_hz", 16000)
		}
		pcm = linearResample(pcm, info.SampleRate, 16000)
		info.SampleRate = 16000
	}
	dur := time.Duration(float64(len(pcm)) / float64(16000) * float64(time.Second))
	if dur > p.cfg.MaxDuration.Duration() {
		return nil, nil, ErrAudioTooLong
	}
	info.Samples = len(pcm)
	return pcm, info, nil
}

func decodeRawPCM16LEMono(data []byte, rate int) ([]float32, *Info, error) {
	if len(data)%2 != 0 {
		return nil, nil, ErrAudioDecodeFailed
	}
	n := len(data) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		v := int16(binary.LittleEndian.Uint16(data[i*2:]))
		out[i] = float32(v) / 32768.0
	}
	return out, &Info{SampleRate: rate, Channels: 1, BitsPerSample: 16, Format: "pcm", Samples: n}, nil
}

func toMono(interleaved []float32, ch int) []float32 {
	if ch <= 1 {
		return interleaved
	}
	n := len(interleaved) / ch
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		var s float32
		for c := 0; c < ch; c++ {
			s += interleaved[i*ch+c]
		}
		out[i] = s / float32(ch)
	}
	return out
}

func linearResample(in []float32, fromHz, toHz int) []float32 {
	if fromHz == toHz {
		return in
	}
	ratio := float64(toHz) / float64(fromHz)
	outLen := int(math.Ceil(float64(len(in)) * ratio))
	out := make([]float32, outLen)
	for i := 0; i < outLen; i++ {
		src := float64(i) / ratio
		i0 := int(math.Floor(src))
		i1 := i0 + 1
		if i1 >= len(in) {
			i1 = len(in) - 1
		}
		frac := float32(src - float64(i0))
		out[i] = in[i0]*(1-frac) + in[i1]*frac
	}
	return out
}

func (p *Processor) decodeViaFFmpeg(ctx context.Context, data []byte, inFormat string) ([]float32, error) {
	timeout := p.cfg.FFmpeg.Timeout.Duration()
	if timeout <= 0 {
		timeout = 90 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, p.cfg.FFmpeg.Binary,
		"-hide_banner", "-loglevel", "error",
		"-f", inFormat,
		"-i", "pipe:0",
		"-vn",
		"-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
		"pipe:1",
	)
	cmd.Stdin = bytes.NewReader(data)
	var out bytes.Buffer
	cmd.Stdout = &out
	var errBuf bytes.Buffer
	cmd.Stderr = &errBuf
	if err := cmd.Run(); err != nil {
		if p.log != nil {
			p.log.Warn("ffmpeg failed", "err", err, "stderr", errBuf.String())
		}
		return nil, fmt.Errorf("%w: ffmpeg: %v", ErrAudioDecodeFailed, err)
	}
	pcm, _, err := decodeRawPCM16LEMono(out.Bytes(), 16000)
	return pcm, err
}

func (p *Processor) decodeFFmpegFromPath(ctx context.Context, path string, inFormat string) ([]float32, error) {
	timeout := p.cfg.FFmpeg.Timeout.Duration()
	if timeout <= 0 {
		timeout = 90 * time.Second
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	args := []string{"-hide_banner", "-loglevel", "error"}
	if inFormat != "" && inFormat != "wav" && inFormat != "pcm" {
		args = append(args, "-f", inFormat)
	}
	// 若配置了 output_dir，则同时落盘一份 16k mono PCM（s16le）便于排查与复用。
	// 注意：该文件为原始 PCM（无 WAV 头），与 API 支持的 .pcm/.raw 一致。
	if p.cfg != nil && strings.TrimSpace(p.cfg.OutputStoreDir()) != "" {
		outDir := strings.TrimSpace(p.cfg.OutputStoreDir())
		_ = os.MkdirAll(outDir, 0750)
		base := filepath.Base(path)
		stem := strings.TrimSuffix(base, filepath.Ext(base))
		outPath := filepath.Join(outDir, stem+".pcm")
		args2 := append([]string(nil), args...)
		args2 = append(args2, "-y", "-i", path, "-vn",
			"-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
			outPath,
		)
		cmd2 := exec.CommandContext(ctx, p.cfg.FFmpeg.Binary, args2...)
		var errBuf2 bytes.Buffer
		cmd2.Stderr = &errBuf2
		if err := cmd2.Run(); err == nil {
			data, rerr := os.ReadFile(outPath)
			if rerr == nil {
				pcm, _, derr := decodeRawPCM16LEMono(data, 16000)
				if derr == nil {
					return pcm, nil
				}
			}
			// 若读取/解码失败，则回退走 pipe 方式（保持兼容性）
		} else if p.log != nil {
			p.log.Warn("ffmpeg file output failed, fallback to pipe", "path", path, "out", outPath, "err", err, "stderr", errBuf2.String())
		}
	}

	args = append(args, "-i", path, "-vn",
		"-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000",
		"pipe:1",
	)
	cmd := exec.CommandContext(ctx, p.cfg.FFmpeg.Binary, args...)
	var out bytes.Buffer
	cmd.Stdout = &out
	var errBuf bytes.Buffer
	cmd.Stderr = &errBuf
	if err := cmd.Run(); err != nil {
		if p.log != nil {
			p.log.Warn("ffmpeg failed", "path", path, "err", err, "stderr", errBuf.String())
		}
		return nil, fmt.Errorf("%w: ffmpeg: %v", ErrAudioDecodeFailed, err)
	}
	pcm, _, err := decodeRawPCM16LEMono(out.Bytes(), 16000)
	return pcm, err
}
