package text

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"unicode/utf8"
)

// SegDictTrie 前向最大匹配分词（纯 Go，对齐 jieba 词典格式；≠ CRF jieba 全功能）。
type SegDictTrie struct {
	root *segNode
	words int
}

type segNode struct {
	term   bool
	child  map[rune]*segNode
}

func newSegNode() *segNode {
	return &segNode{child: make(map[rune]*segNode)}
}

// LoadSegDictTrie 从 jieba 主词典（word logfreq tag）与用户词典（每行一词）构建 trie。
// 路径对应文件不存在时跳过（便于仅有 user 或简化部署）；二者皆无或均无有效词条则返回错误。
func LoadSegDictTrie(corePath, usrPath string) (*SegDictTrie, error) {
	t := &SegDictTrie{root: newSegNode(), words: 0}
	if corePath != "" {
		if st, err := os.Stat(corePath); err == nil && !st.IsDir() {
			n, err := t.loadCoreDict(corePath)
			if err != nil {
				return nil, fmt.Errorf("seg dict core %s: %w", corePath, err)
			}
			t.words += n
		}
	}
	if usrPath != "" {
		if st, err := os.Stat(usrPath); err == nil && !st.IsDir() {
			n, err := t.loadUsrDict(usrPath)
			if err != nil {
				return nil, fmt.Errorf("seg dict usr %s: %w", usrPath, err)
			}
			t.words += n
		}
	}
	if t.words == 0 {
		return nil, fmt.Errorf("seg dict: no words loaded (missing jieba.c.dict / jieba_usr_dict?)")
	}
	return t, nil
}

func (t *SegDictTrie) loadCoreDict(path string) (inserted int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	// 行较长时提高缓冲
	buf := make([]byte, 0, 64*1024)
	sc.Buffer(buf, 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.Fields(line)
		if len(parts) < 2 {
			continue
		}
		word := parts[0]
		if word == "" {
			continue
		}
		if t.insertWord(word) {
			inserted++
		}
	}
	return inserted, sc.Err()
}

func (t *SegDictTrie) loadUsrDict(path string) (inserted int, err error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	buf := make([]byte, 0, 64*1024)
	sc.Buffer(buf, 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if t.insertWord(line) {
			inserted++
		}
	}
	return inserted, sc.Err()
}

func (t *SegDictTrie) insertWord(word string) bool {
	rs := []rune(word)
	if len(rs) == 0 {
		return false
	}
	n := t.root
	for _, r := range rs {
		next, ok := n.child[r]
		if !ok {
			next = newSegNode()
			n.child[r] = next
		}
		n = next
	}
	if n.term {
		return false
	}
	n.term = true
	return true
}

// longestPrefix 从 rs 起点开始的最长词典词长度（rune 数）；无命中返回 0。
func (t *SegDictTrie) longestPrefix(rs []rune) int {
	if t == nil || t.root == nil || len(rs) == 0 {
		return 0
	}
	n := t.root
	best := 0
	for i := 0; i < len(rs); i++ {
		next, ok := n.child[rs[i]]
		if !ok {
			break
		}
		n = next
		if n.term {
			best = i + 1
		}
	}
	return best
}

// SegmentCJK 对连续 CJK/非 ASCII 片段做前向最大匹配；无词典命中时退化为单字。
func (t *SegDictTrie) SegmentCJK(rs []rune) []string {
	if len(rs) == 0 {
		return nil
	}
	var out []string
	i := 0
	for i < len(rs) {
		L := t.longestPrefix(rs[i:])
		if L <= 0 {
			L = 1
		}
		out = append(out, string(rs[i:i+L]))
		i += L
	}
	return out
}

// Words 已插入词条数（含重复路径合并，同一词仅计一次为新 insert）。
func (t *SegDictTrie) Words() int { return t.words }

// segmentMixed 将一段无空格字符串切成标点模型 token：ASCII 连续块为一段，其余走 CJK 最大匹配。
func (t *SegDictTrie) segmentMixed(s string) []string {
	if s == "" {
		return nil
	}
	if t == nil || t.root == nil || t.words == 0 {
		return nil
	}
	var out []string
	i := 0
	for i < len(s) {
		if b := s[i]; b < utf8.RuneSelf && b != 0 {
			j := i
			for j < len(s) && s[j] < utf8.RuneSelf && s[j] != 0 {
				j++
			}
			out = append(out, s[i:j])
			i = j
			continue
		}
		r, sz := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && sz == 1 {
			i++
			continue
		}
		j := i
		var rs []rune
		for j < len(s) {
			rr, ssz := utf8.DecodeRuneInString(s[j:])
			if rr == utf8.RuneError && ssz == 1 {
				j++
				continue
			}
			if rr < utf8.RuneSelf && rr != 0 {
				break
			}
			rs = append(rs, rr)
			j += ssz
		}
		if len(rs) == 0 {
			i += sz
			continue
		}
		for _, piece := range t.SegmentCJK(rs) {
			out = append(out, piece)
		}
		i = j
	}
	return out
}
