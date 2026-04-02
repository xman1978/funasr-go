package server

import (
	"log/slog"
	"net/http"
	"strconv"
	"time"

	"funasr-go/internal/app"
	"funasr-go/internal/config"
	"funasr-go/internal/stream"
)

// NewHTTPServer 组装路由与超时。pageRoot 为含 page/*.html 的项目根（默认 "."）。
func NewHTTPServer(a *app.Application, cfg *config.Config, pageRoot string) *http.Server {
	mux := http.NewServeMux()
	log := a.Log
	if log == nil {
		log = slog.Default()
	}

	base := RecoverMiddleware(log, RequestLogMiddleware(log, mux))

	mux.HandleFunc("/health", healthHandler(a))
	registerOfflineRoutes(mux, a)
	stream.RegisterWS(mux, a)

	if cfg.Metrics.Enabled && a.Metrics != nil {
		mux.Handle(cfg.Metrics.Path, a.Metrics.Handler())
		log.Info("metrics endpoint", "path", cfg.Metrics.Path)
	}

	if cfg.Server.EnableTestPage {
		mux.HandleFunc("/online", onlinePageHandler(log, pageRoot))
		mux.HandleFunc("/offline", offlinePageHandler(log, pageRoot))
		log.Info("test pages enabled", "online", "/online", "offline", "/offline", "page_root", pageRoot)
	}

	s := &http.Server{
		Addr:              cfg.Server.Host + ":" + strconv.Itoa(cfg.Server.Port),
		Handler:           base,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       time.Duration(cfg.Server.ReadTimeout),
		WriteTimeout:      time.Duration(cfg.Server.WriteTimeout),
		IdleTimeout:       time.Duration(cfg.Server.IdleTimeout),
	}
	return s
}
