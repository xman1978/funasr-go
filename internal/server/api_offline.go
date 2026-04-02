package server

import (
	"encoding/json"
	"io"
	"log/slog"
	"net/http"

	"funasr-go/internal/app"
	"funasr-go/internal/offline"
	"funasr-go/internal/pipeline"
)

const apiPrefix = "/asr/api/v1/file"

type envelope struct {
	Message string `json:"message"`
	Result  string `json:"result"`
	Status  string `json:"status"`
}

type startAsrReq struct {
	AudioID  string `json:"audioId"`
	Hotwords string `json:"hotwords"`
}

type asrResultReq struct {
	TaskID string `json:"taskId"`
}

type asrResultsReq struct {
	TaskIDs []string `json:"taskIds"`
}

func registerOfflineRoutes(mux *http.ServeMux, a *app.Application) {
	log := a.Log
	if log == nil {
		log = slog.Default()
	}
	if a.Store == nil || a.Pipeline == nil {
		log.Warn("offline api disabled (store or pipeline nil)")
		return
	}
	mux.HandleFunc(apiPrefix+"/upload", recoverJSON(log, uploadHandler(a)))
	mux.HandleFunc(apiPrefix+"/startAsr", recoverJSON(log, startAsrHandler(a)))
	mux.HandleFunc(apiPrefix+"/asrResult", recoverJSON(log, asrResultHandler(a)))
	mux.HandleFunc(apiPrefix+"/asrResults", recoverJSON(log, asrResultsHandler(a)))
}

func recoverJSON(log *slog.Logger, h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if rec := recover(); rec != nil {
				log.Error("handler panic", "panic", rec)
				writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{
					Message: "internal error",
					Result:  "-1",
					Status:  "500",
				})
			}
		}()
		h(w, r)
	}
}

func uploadHandler(a *app.Application) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		_ = r.ParseMultipartForm(100 << 20)
		f, hdr, err := r.FormFile("file")
		if err != nil {
			writeEnv(w, envelope{Message: "missing file", Result: "", Status: "400"})
			return
		}
		defer f.Close()
		id, err := a.Store.SaveUpload(hdr)
		if err != nil {
			writeEnv(w, envelope{Message: err.Error(), Result: "", Status: "500"})
			return
		}
		if a.Log != nil {
			a.Log.Info("api upload ok", "audioId", id)
		}
		writeEnv(w, envelope{Message: "", Result: id, Status: "200"})
	}
}

func startAsrHandler(a *app.Application) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req startAsrReq
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
			writeEnv(w, envelope{Message: "bad json", Result: "", Status: "400"})
			return
		}
		if a.Hotwords != nil {
			_ = a.Hotwords.Merge(req.Hotwords)
		}
		tid, err := a.Store.CreateTask(req.AudioID, req.Hotwords)
		if err != nil {
			writeEnv(w, envelope{Message: err.Error(), Result: "-1", Status: "200"})
			return
		}
		writeEnv(w, envelope{Message: "", Result: tid, Status: "200"})
	}
}

func asrResultHandler(a *app.Application) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req asrResultReq
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
			writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{Message: "bad json", Result: "-1", Status: "400"})
			return
		}
		t, ok := a.Store.GetTask(req.TaskID)
		if !ok {
			writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{Message: "unknown taskId", Result: "-1", Status: "200"})
			return
		}
		switch t.State {
		case offline.TaskQueued, offline.TaskRunning:
			writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{Message: "", Result: "1", Status: "200", Data: nil})
		case offline.TaskDone:
			writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{Message: "", Result: "0", Status: "200", Data: t.Result})
		case offline.TaskFailed:
			writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{Message: t.ErrMsg, Result: "-1", Status: "200", Data: nil})
		default:
			writeJSON(w, http.StatusOK, pipeline.TaskPollEnvelope{Message: "", Result: "1", Status: "200"})
		}
	}
}

func asrResultsHandler(a *app.Application) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req asrResultsReq
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
			writeJSON(w, http.StatusOK, map[string]any{"message": "bad json", "result": "", "status": "400", "data": nil})
			return
		}
		list := make([]pipeline.TaskResultItem, 0, len(req.TaskIDs))
		for _, id := range req.TaskIDs {
			t, ok := a.Store.GetTask(id)
			if !ok {
				list = append(list, pipeline.TaskResultItem{TaskID: id, Response: pipeline.TaskPollEnvelope{Message: "unknown", Result: "-1", Status: "200"}})
				continue
			}
			var inner pipeline.TaskPollEnvelope
			switch t.State {
			case offline.TaskQueued, offline.TaskRunning:
				inner = pipeline.TaskPollEnvelope{Result: "1", Status: "200"}
			case offline.TaskDone:
				inner = pipeline.TaskPollEnvelope{Result: "0", Status: "200", Data: t.Result}
			case offline.TaskFailed:
				inner = pipeline.TaskPollEnvelope{Message: t.ErrMsg, Result: "-1", Status: "200"}
			}
			list = append(list, pipeline.TaskResultItem{TaskID: id, Response: inner})
		}
		writeJSON(w, http.StatusOK, map[string]any{"message": "", "result": "", "status": "200", "data": list})
	}
}

func writeEnv(w http.ResponseWriter, e envelope) {
	writeJSON(w, http.StatusOK, e)
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
