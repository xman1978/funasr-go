package engine

import (
	"encoding/json"
	"fmt"
	"os"
)

// LoadTokensJSON 加载 Paraformer tokens.json（字符串数组）。
func LoadTokensJSON(path string) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read tokens %s: %w", path, err)
	}
	var toks []string
	if err := json.Unmarshal(raw, &toks); err != nil {
		return nil, fmt.Errorf("tokens json: %w", err)
	}
	if len(toks) == 0 {
		return nil, fmt.Errorf("empty tokens")
	}
	return toks, nil
}

// BlankID 默认真值键为首个 "<blank>"；否则 0。
func BlankID(vocab []string) int {
	for i, s := range vocab {
		if s == "<blank>" {
			return i
		}
	}
	return 0
}
