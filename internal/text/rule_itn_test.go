package text

import "testing"

func TestRuleITN_Normalize(t *testing.T) {
	r := NewRuleITN(false, 7)
	cases := []struct {
		in, want string
	}{
		{"二零二六年四月一日", "2026年4月1日"},
		{"二〇二六年十一月十五日", "2026年11月15日"},
		{"三块五毛", "3.5元"},
		{"十元五角", "10.5元"},
		{"三元", "3元"},
		{"一点二三", "1.23"},
		{"十二点三四", "12.34"},
		{"我的电话是一三八零零一二三四五六七", "我的电话是138001234567"},
		{"十二万三千四百五十六", "123456"},
		{"三亿五千万", "350000000"},
	}
	for _, tc := range cases {
		got := r.Normalize(tc.in)
		if got != tc.want {
			t.Errorf("Normalize(%q)\n got  %q\n want %q", tc.in, got, tc.want)
		}
	}
}

func TestChineseToInt(t *testing.T) {
	cases := []struct {
		in   string
		want int64
	}{
		{"十二", 12},
		{"一百二十三", 123},
		{"九千八百七十六", 9876},
		{"十二万三千", 123000},
	}
	for _, tc := range cases {
		got, ok := chineseToInt(tc.in)
		if !ok || got != tc.want {
			t.Errorf("chineseToInt(%q) = %v,%v want %v,true", tc.in, got, ok, tc.want)
		}
	}
}
