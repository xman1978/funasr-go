// Command asr-server 提供 FunASR-Go HTTP/WebSocket 服务入口（分阶段实现）。
package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"funasr-go/internal/app"
	"funasr-go/internal/audio"
	"funasr-go/internal/config"
	"funasr-go/internal/dispatcher"
	"funasr-go/internal/engine"
	"funasr-go/internal/hotwords"
	"funasr-go/internal/logging"
	"funasr-go/internal/metrics"
	"funasr-go/internal/offline"
	"funasr-go/internal/pipeline"
	"funasr-go/internal/server"
	"funasr-go/internal/speaker"
	"funasr-go/internal/text"
	"funasr-go/internal/vad"

	ort "github.com/yalue/onnxruntime_go"
)

// applyBundledONNXRuntimePath 在 InitializeEnvironment 之前调用。
// 优先级：FUNASR_ONNX_LIB → ONNXRUNTIME_SHARED_LIBRARY_PATH →
// 当前工作目录或可执行文件目录下的 onnxruntime/ 内常见库文件名。
func applyBundledONNXRuntimePath() {
	if p := strings.TrimSpace(os.Getenv("FUNASR_ONNX_LIB")); p != "" {
		slog.Info("加载onnxruntime动态库", "path", p)
		ort.SetSharedLibraryPath(p)
		return
	}
	if p := strings.TrimSpace(os.Getenv("ONNXRUNTIME_SHARED_LIBRARY_PATH")); p != "" {
		slog.Info("加载onnxruntime动态库", "path", p)
		ort.SetSharedLibraryPath(p)
		return
	}
	if p := findBundledONNXLib(); p != "" {
		slog.Info("加载onnxruntime动态库", "path", p)
		ort.SetSharedLibraryPath(p)
	}
}

func findBundledONNXLib() string {
	bases := make([]string, 0, 2)
	if wd, err := os.Getwd(); err == nil {
		bases = append(bases, wd)
	}
	if d := executableDir(); d != "" {
		bases = append(bases, d)
	}
	for _, base := range bases {
		sub := filepath.Join(base, "onnxruntime")
		if p := pickONNXLibInDir(sub); p != "" {
			return p
		}
	}
	return ""
}

func executableDir() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(exe); err == nil {
		exe = resolved
	}
	return filepath.Dir(exe)
}

func pickONNXLibInDir(dir string) string {
	st, err := os.Stat(dir)
	if err != nil || !st.IsDir() {
		return ""
	}

	var names string
	switch runtime.GOOS {
	case "windows":
		if strings.Contains(runtime.GOARCH, "arm64") {
			names = "onnxruntime-win-arm64.dll"
		} else if strings.Contains(runtime.GOARCH, "amd64") {
			names = "onnxruntime-win-amd64.dll"
		} else {
			return ""
		}
	case "darwin":
		if strings.Contains(runtime.GOARCH, "arm64") {
			names = "libonnxruntime-macos-arm64.dylib"
		} else if strings.Contains(runtime.GOARCH, "amd64") {
			names = "libonnxruntime-macos-amd64.dylib"
		} else {
			return ""
		}
	case "linux":
		if strings.Contains(runtime.GOARCH, "aarch64") {
			names = "libonnxruntime-linux-aarch64.so"
		} else if strings.Contains(runtime.GOARCH, "amd64") {
			names = "libonnxruntime-linux-amd64.so"
		} else {
			return ""
		}
	default:
		return ""
	}

	p := filepath.Join(dir, names)
	if isRegularFile(p) {
		abs, err := filepath.Abs(p)
		if err != nil {
			return ""
		}
		return abs
	}

	return ""
}

func isRegularFile(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}

func main() {
	configPath := flag.String("config", "", "path to config.yml (default: env ASR_CONFIG or ./config.yml)")
	pageRoot := flag.String("page", ".", "repo root containing page/*.html for /online and /offline")
	flag.Parse()

	cfg, loadedFrom, err := config.Load(*configPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "config: %v\n", err)
		os.Exit(1)
	}

	log, logCloser, err := logging.New(&cfg.Log)
	if err != nil {
		fmt.Fprintf(os.Stderr, "logging: %v\n", err)
		os.Exit(1)
	}
	defer logCloser.Close()

	slog.SetDefault(log)
	log.Info("starting asr-server",
		"config", loadedFrom,
		"pid", os.Getpid(),
		"execution_provider", cfg.Model.ExecutionProvider,
	)
	if strings.ToLower(cfg.Model.ExecutionProvider) != "cpu" {
		log.Warn("非 CPU EP 尚未在本仓库接线，Session 仍按 CPU 创建（阶段 7 对齐 §1.5）")
	}

	applyBundledONNXRuntimePath()
	ortErr := ort.InitializeEnvironment()
	if ortErr != nil {
		log.Error("onnxruntime InitializeEnvironment failed — 检查 ORT_DYLIB_PATH / PATH 是否包含 onnxruntime 动态库", "err", ortErr)
	} else {
		log.Info("onnxruntime environment initialized")
		defer ort.DestroyEnvironment()
	}

	warn := cfg.CheckModelPathsExist()
	for _, w := range warn {
		log.Warn("model path check", "issue", w)
	}

	application := &app.Application{
		ConfigPath:        loadedFrom,
		Config:            cfg,
		Log:               log,
		ORTInitialized:    ortErr == nil,
		ModelPathWarnings: warn,
		Metrics:           metrics.NewRegistry(),
	}

	if ortErr == nil {
		pool, perr := engine.NewPool(log, cfg)
		if perr != nil {
			log.Error("engine pool", "err", perr)
		} else {
			if werr := pool.Warmup(pool.MaxSize()); werr != nil {
				log.Error("engine warmup", "err", werr)
				pool.Close()
			} else {
				application.EnginePool = pool
				log.Info("engine pool ready", "size", pool.MaxSize())
			}
		}
	}

	puncR, _ := text.NewPuncRestorer(log, cfg, ortErr == nil)
	application.Punc = puncR
	application.RuleITN = text.NewRuleITN(cfg.Model.RuleITN.Disabled, cfg.Model.RuleITN.PhoneMinDigits)

	if ortErr == nil {
		vadStreamPool, wsVErr := vad.NewStreamPool(log, cfg, true)
		if wsVErr != nil {
			log.Error("websocket vad pool", "err", wsVErr)
		} else if vadStreamPool != nil {
			application.VADStreamPool = vadStreamPool
			log.Info("websocket vad pool ready", "size", vadStreamPool.MaxSize())
		}
	}

	st, serr := offline.NewStore(log, &cfg.Audio)
	if serr != nil {
		log.Error("offline store", "err", serr)
	} else {
		application.Store = st
		proc := audio.NewProcessor(log, &cfg.Audio)
		var vadOff *vad.FsmnVADPool
		if ortErr == nil {
			var vadErr error
			vadOff, vadErr = vad.NewOfflinePool(log, cfg, true)
			if vadErr != nil {
				log.Error("offline vad pool", "err", vadErr)
				vadOff = nil
			} else if vadOff != nil {
				log.Info("offline vad pool ready", "size", vadOff.MaxSize())
			}
		}
		spk, spkErr := speaker.NewService(log, cfg, ortErr == nil)
		if spkErr != nil {
			log.Error("speaker service init", "err", spkErr)
		} else if cfg.Model.Speaker.Enabled {
			if spk != nil {
				log.Info("speaker clustering loaded", "onnx", cfg.Model.Speaker.ONNX)
			} else {
				log.Warn("speaker enabled but not loaded (set model.speaker.onnx or disable model.speaker.enabled)")
			}
		}
		asrChunkSec := cfg.Audio.OfflineASRChunkSec
		if asrChunkSec <= 0 {
			asrChunkSec = 120
		}
		asrChunkSamples := asrChunkSec * 16000
		segPar := cfg.Audio.ResolvedOfflineSegmentConcurrency()
		application.Pipeline = pipeline.NewOffline(log, application.EnginePool, proc, puncR, application.RuleITN, asrChunkSamples, vadOff, spk, segPar)
		application.Disp = dispatcher.New(log, 2)
		application.Hotwords = hotwords.NewManager(log, &cfg.Hotwords)
		if e := application.Hotwords.ReloadFromFile(); e != nil && cfg.Hotwords.Enabled {
			log.Debug("initial hotwords load", "err", e)
		}
		wctx, wcancel := context.WithCancel(context.Background())
		application.RegisterWorkerCancel(wcancel)
		taskTimeout := cfg.Audio.OfflineTaskTimeout.Duration()
		if taskTimeout <= 0 {
			taskTimeout = 3 * time.Hour
		}
		go offline.RunWorker(wctx, log, st, application.Pipeline, application.Disp, taskTimeout)
		log.Info("offline worker started", "offline_task_timeout", taskTimeout.String(), "offline_asr_chunk_sec", asrChunkSec, "offline_segment_concurrency", segPar)
	}

	addr := fmt.Sprintf("%s:%d", cfg.Server.Host, cfg.Server.Port)
	srv := server.NewHTTPServer(application, cfg, *pageRoot)

	go func() {
		log.Info("http listen", "addr", addr)
		if err := srv.ListenAndServe(); err != nil && !errorsIsClosed(err) {
			log.Error("http server", "err", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	log.Info("shutdown signal received")

	application.StopWorkers()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
	if application.VADStreamPool != nil {
		application.VADStreamPool.Close()
		application.VADStreamPool = nil
	}
	if application.Pipeline != nil {
		_ = application.Pipeline.Close()
	}
	if application.EnginePool != nil {
		application.EnginePool.Close()
	}
	log.Info("bye")
}

func errorsIsClosed(err error) bool {
	return err == http.ErrServerClosed
}
