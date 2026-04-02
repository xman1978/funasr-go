package text

import "testing"

func TestSplitSentences(t *testing.T) {
	s := SplitSentences("你好。世界！结束")
	if len(s) != 3 {
		t.Fatal(s)
	}
}
