package server

import (
	"net/http"
	"os"
	"path/filepath"

	"log/slog"
)

// servePage 从 pageRoot/page/<name> 提供静态 HTML。
func servePage(log *slog.Logger, pageRoot, name string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		p := filepath.Join(pageRoot, "page", name)
		p = filepath.Clean(p)
		st, err := os.Stat(p)
		if err != nil || st.IsDir() {
			if log != nil {
				log.Warn("page missing", "path", p, "err", err)
			}
			http.Error(w, "page not found at "+p+" — use -page <repo_root> or run from project root", http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		http.ServeFile(w, r, p)
	}
}

// onlinePageHandler 实时转录风格页（路由 /online）：page/online-transcribe.html
func onlinePageHandler(log *slog.Logger, pageRoot string) http.HandlerFunc {
	return servePage(log, pageRoot, "online-transcribe.html")
}

// offlinePageHandler 离线上传转录页：page/offline-transcribe.html
func offlinePageHandler(log *slog.Logger, pageRoot string) http.HandlerFunc {
	return servePage(log, pageRoot, "offline-transcribe.html")
}
