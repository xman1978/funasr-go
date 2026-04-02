package text

import (
	"path/filepath"
	"reflect"
	"testing"
)

func TestLoadSegDictTrie(t *testing.T) {
	core := filepath.Join("testdata", "seg_core.dict")
	usr := filepath.Join("testdata", "seg_usr.dict")
	tr, err := LoadSegDictTrie(core, usr)
	if err != nil {
		t.Fatal(err)
	}
	if tr.Words() < 4 {
		t.Fatalf("words=%d", tr.Words())
	}
	got := tr.SegmentCJK([]rune("中国人民共和国万岁"))
	want := []string{"中国", "人民共和国", "万岁"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
	got2 := tr.segmentMixed("hello北京自定义词")
	if len(got2) < 3 {
		t.Fatalf("got %v", got2)
	}
}

func TestPuncTokenizeWithSeg(t *testing.T) {
	core := filepath.Join("testdata", "seg_core.dict")
	usr := filepath.Join("testdata", "seg_usr.dict")
	tr, err := LoadSegDictTrie(core, usr)
	if err != nil {
		t.Fatal(err)
	}
	tok := map[string]int{"中国": 1, "人民共和国": 2, "万岁": 3, "hello": 4}
	strs, ids := puncTokenize("hello 中国人民共和国万岁", tok, 0, tr)
	if len(strs) != len(ids) {
		t.Fatalf("len str %d ids %d", len(strs), len(ids))
	}
	var joined string
	for _, s := range strs {
		joined += s
	}
	if joined != "hello中国人民共和国万岁" {
		t.Fatalf("concat %q", joined)
	}
}
