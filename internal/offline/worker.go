package offline

import (
	"context"
	"log/slog"
	"time"

	"funasr-go/internal/dispatcher"
	"funasr-go/internal/pipeline"
)

// RunWorker 消费 Store 队列，执行离线转写；与 ctx 一同退出。taskTimeout 为单任务上限（如 3h）。
func RunWorker(ctx context.Context, log *slog.Logger, st *Store, pipe *pipeline.Offline, disp *dispatcher.Dispatcher, taskTimeout time.Duration) {
	for {
		select {
		case <-ctx.Done():
			if log != nil {
				log.Info("offline worker stopping")
			}
			return
		case tid := <-st.TaskQueue():
			runOne(ctx, log, st, pipe, disp, tid, taskTimeout)
		}
	}
}

func runOne(ctx context.Context, log *slog.Logger, st *Store, pipe *pipeline.Offline, disp *dispatcher.Dispatcher, tid string, taskTimeout time.Duration) {
	t, ok := st.GetTask(tid)
	if !ok {
		return
	}
	st.SetTaskState(tid, TaskRunning, nil, "")

	if taskTimeout <= 0 {
		taskTimeout = 3 * time.Hour
	}
	job := func() error {
		cctx, cancel := context.WithTimeout(ctx, taskTimeout)
		defer cancel()
		if log != nil {
			log.Info("offline task run", "taskId", tid, "format", t.Format)
		}
		data, err := pipe.TranscribeAudioPath(cctx, t.TempPath, t.Format)
		if err != nil {
			st.SetTaskState(tid, TaskFailed, nil, err.Error())
			if log != nil {
				log.Error("offline task failed", "taskId", tid, "err", err)
			}
			return err
		}
		st.SetTaskState(tid, TaskDone, data, "")
		if log != nil {
			log.Info("offline task done", "taskId", tid, "segments", len(data))
		}
		return nil
	}
	if disp != nil {
		if err := disp.WithOfflineSlot(ctx, job); err != nil && log != nil {
			log.Warn("offline dispatcher", "taskId", tid, "err", err)
			st.SetTaskState(tid, TaskFailed, nil, err.Error())
		}
		return
	}
	_ = job()
}
