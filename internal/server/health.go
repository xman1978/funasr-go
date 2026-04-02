package server

import (
	"encoding/json"
	"log/slog"
	"net/http"

	"funasr-go/internal/app"
)

func healthHandler(a *app.Application) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		st := a.HealthStatus()
		code := http.StatusOK
		if !st.OK {
			code = http.StatusServiceUnavailable
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		if err := json.NewEncoder(w).Encode(st); err != nil {
			slog.Default().Warn("health encode failed", "err", err)
		}
	}
}
