package text

import (
	"strings"
	"unicode/utf8"
)

// SplitSentences 按句末标点切分（保留标点在句尾）。无标点时整段为一句。
func SplitSentences(s string) []string {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil
	}
	isEnd := func(r rune) bool {
		switch r {
		case '。', '！', '？', '；', '!', '?':
			return true
		default:
			return false
		}
	}
	var out []string
	var b strings.Builder
	for _, r := range s {
		b.WriteRune(r)
		if isEnd(r) {
			t := strings.TrimSpace(b.String())
			if t != "" {
				out = append(out, t)
			}
			b.Reset()
		}
	}
	if tail := strings.TrimSpace(b.String()); tail != "" {
		out = append(out, tail)
	}
	if len(out) == 0 {
		return []string{s}
	}
	return out
}

// RuneLen 字符数（rune），用于时间分配。
func RuneLen(s string) int { return utf8.RuneCountInString(s) }
