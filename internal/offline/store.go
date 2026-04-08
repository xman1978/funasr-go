package offline

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"funasr-go/internal/config"
	"funasr-go/internal/pipeline"
)

// TaskState 离线任务状态。
type TaskState string

const (
	TaskQueued  TaskState = "queued"
	TaskRunning TaskState = "running"
	TaskDone    TaskState = "done"
	TaskFailed  TaskState = "failed"
)

// Task 内存态异步任务。
type Task struct {
	ID       string
	AudioID  string
	State    TaskState
	Created  time.Time
	Hotwords string
	Result   []pipeline.AsrText
	ErrMsg   string
	TempPath string
	Format   string
}

// Store MVP：进程内 map；生产可换 DB。
type Store struct {
	log       *slog.Logger
	mu        sync.RWMutex
	audios    map[string]*audioRec
	tasks     map[string]*Task
	uploadDir string
	queue     chan string
}

type audioRec struct {
	id       string
	path     string
	format   string
	uploaded time.Time
}

func NewStore(log *slog.Logger, cfg *config.AudioConfig) (*Store, error) {
	dir := ""
	if cfg != nil && strings.TrimSpace(cfg.RawStoreDir()) != "" {
		dir = strings.TrimSpace(cfg.RawStoreDir())
	} else {
		dir = filepath.Join(os.TempDir(), "funasr-go-uploads")
	}
	if err := os.MkdirAll(dir, 0750); err != nil {
		return nil, err
	}
	return &Store{
		log:       log,
		audios:    make(map[string]*audioRec),
		tasks:     make(map[string]*Task),
		uploadDir: dir,
		queue:     make(chan string, 256),
	}, nil
}

func randomID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// SaveUpload 保存 multipart 文件，返回 audioId（不透明）。
func (s *Store) SaveUpload(fileHeader *multipart.FileHeader) (string, error) {
	f, err := fileHeader.Open()
	if err != nil {
		return "", err
	}
	defer f.Close()
	id := randomID()
	ext := filepath.Ext(fileHeader.Filename)
	if ext == "" {
		ext = ".bin"
	}
	dest := filepath.Join(s.uploadDir, id+ext)
	out, err := os.Create(dest)
	if err != nil {
		return "", err
	}
	if _, err := io.Copy(out, f); err != nil {
		out.Close()
		_ = os.Remove(dest)
		return "", err
	}
	_ = out.Close()
	format := inferFormat(ext)
	if format == "" {
		_ = os.Remove(dest)
		return "", fmt.Errorf("unsupported audio extension %s", ext)
	}
	s.mu.Lock()
	s.audios[id] = &audioRec{id: id, path: dest, format: format, uploaded: time.Now()}
	s.mu.Unlock()
	if s.log != nil {
		s.log.Info("offline upload saved", "audioId", id, "path", dest, "format", format)
	}
	return id, nil
}

// inferFormat 返回与 internal/audio.Processor.Decode 一致的格式关键字：
// wav/pcm 走内建解析；其余需 ffmpeg.enabled，且 -f 使用 FFmpeg 输入 demuxer 名称。
// 视频容器仅抽取音轨（见 Processor.decodeFFmpegFromPath 的 -vn）。
func inferFormat(ext string) string {
	switch strings.ToLower(ext) {
	case ".wav", ".wave":
		return "wav"
	case ".pcm", ".raw":
		return "pcm"
	case ".mp3":
		return "mp3"
	// QuickTime / ISO BMFF（m4a、mp4、mov 等）在 FFmpeg 中 demuxer 名为 mov
	case ".m4a", ".mp4", ".m4b", ".mov", ".3gp", ".3g2":
		return "mov"
	case ".aac":
		return "aac"
	case ".ogg", ".oga", ".opus":
		return "ogg"
	case ".flac":
		return "flac"
	// 常见视频容器：demuxer 名与 FFmpeg -f 一致
	case ".mkv", ".mka":
		return "matroska"
	case ".webm":
		return "webm"
	case ".avi":
		return "avi"
	case ".flv", ".f4v":
		return "flv"
	case ".wmv", ".asf":
		return "asf"
	case ".mpeg", ".mpg", ".mpe", ".vob":
		return "mpeg"
	case ".ts", ".m2ts", ".mts":
		return "mpegts"
	default:
		return ""
	}
}

// CreateTask 由 startAsr 调用。
func (s *Store) CreateTask(audioID string, hotwords string) (taskID string, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ar, ok := s.audios[audioID]
	if !ok {
		return "", fmt.Errorf("unknown audioId")
	}
	tid := randomID()
	s.tasks[tid] = &Task{
		ID: tid, AudioID: audioID, State: TaskQueued, Created: time.Now(),
		Hotwords: hotwords, TempPath: ar.path, Format: ar.format,
	}
	if s.log != nil {
		s.log.Info("offline task created", "taskId", tid, "audioId", audioID)
	}
	select {
	case s.queue <- tid:
	default:
		if s.log != nil {
			s.log.Warn("offline task queue full", "taskId", tid)
		}
	}
	return tid, nil
}

// TaskQueue 供 worker 消费。
func (s *Store) TaskQueue() <-chan string { return s.queue }

func (s *Store) SetTaskState(taskID string, st TaskState, res []pipeline.AsrText, errMsg string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	t, ok := s.tasks[taskID]
	if !ok {
		return
	}
	t.State = st
	t.Result = res
	t.ErrMsg = errMsg
}

func (s *Store) GetTask(taskID string) (*Task, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	t, ok := s.tasks[taskID]
	if !ok {
		return nil, false
	}
	cp := *t
	if t.Result != nil {
		cp.Result = append([]pipeline.AsrText(nil), t.Result...)
	}
	return &cp, true
}
