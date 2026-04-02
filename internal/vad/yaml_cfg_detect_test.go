package vad

import (
	"path/filepath"
	"runtime"
	"testing"
)

func TestLoadVADDetectModeDefault(t *testing.T) {
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Skip("no caller")
	}
	root := filepath.Join(filepath.Dir(file), "..", "..")
	cfg := filepath.Join(root, "models", "speech_fsmn_vad_zh-cn-16k-common-onnx", "config.yaml")
	y, err := loadVADYAML(cfg)
	if err != nil {
		t.Skipf("model config not present: %v", err)
	}
	if y.ModelConf.DetectMode == nil || *y.ModelConf.DetectMode != 1 {
		t.Fatalf("detect_mode: want 1, got %v", y.ModelConf.DetectMode)
	}
}
