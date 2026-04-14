package text

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"
)

// RuleITN 规则引擎逆文本规范化（替代 FST ITN）：中文数字、日期、金额、小数、电话号等。
type RuleITN struct {
	enabled        bool
	phoneMinDigits int
}

// NewRuleITN 由 main 注入 config.model.rule_itn；disabled=false 表示启用。phoneMinDigits<=0 时用 7。
func NewRuleITN(disabled bool, phoneMinDigits int) *RuleITN {
	n := phoneMinDigits
	if n <= 0 {
		n = 7
	}
	return &RuleITN{enabled: !disabled, phoneMinDigits: n}
}

// Normalize 对标点后的文本做规则 ITN；未启用时原样返回。
func (r *RuleITN) Normalize(s string) string {
	if r == nil || !r.enabled || s == "" {
		return s
	}
	s = normalizeDates(s)
	s = normalizeMoney(s)
	s = normalizePercents(s)
	s = normalizeDecimals(s)
	s = normalizePhone(s, r.phoneMinDigits)
	s = normalizeWanYiNumbers(s)
	s = normalizeMetricUnits(s)
	return s
}

// --- 数字映射 ---

var digitRunes = map[rune]int64{
	'零': 0, '〇': 0,
	'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
	'幺': 1, // 电话常用
}

func isDigitRune(r rune) bool {
	_, ok := digitRunes[r]
	return ok
}

func spokenDigitToByte(r rune) (byte, bool) {
	d, ok := digitRunes[r]
	if !ok {
		return 0, false
	}
	return byte('0' + d), true
}

func replaceTwo(s string) string { return strings.ReplaceAll(s, "两", "二") }

// chineseToInt 解析中文整数（含万/亿），不含「点」小数。
func chineseToInt(s string) (int64, bool) {
	s = strings.TrimSpace(replaceTwo(s))
	if s == "" {
		return 0, true
	}
	if i := strings.Index(s, "亿"); i >= 0 {
		a, ok1 := chineseToInt(s[:i])
		b, ok2 := chineseToInt(s[i+utf8.RuneLen('亿'):])
		if !ok1 || !ok2 {
			return 0, false
		}
		return a*100000000 + b, true
	}
	if i := strings.Index(s, "万"); i >= 0 {
		a, ok1 := chineseToInt(s[:i])
		b, ok2 := chineseToInt(s[i+utf8.RuneLen('万'):])
		if !ok1 || !ok2 {
			return 0, false
		}
		return a*10000 + b, true
	}
	return parseUnderTenThousand(s)
}

func parseUnderTenThousand(s string) (int64, bool) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, true
	}
	if s == "十" {
		return 10, true
	}
	for _, u := range []struct {
		sep string
		m   int64
	}{
		{"千", 1000},
		{"百", 100},
		{"十", 10},
	} {
		if idx := strings.Index(s, u.sep); idx >= 0 {
			left := s[:idx]
			right := s[idx+len(u.sep):]
			var lv int64 = 1
			if left != "" {
				var ok bool
				lv, ok = parseUnderTenThousand(left)
				if !ok {
					return 0, false
				}
			}
			rv, ok := parseUnderTenThousand(right)
			if !ok {
				return 0, false
			}
			return lv*u.m + rv, true
		}
	}
	rs := []rune(s)
	if len(rs) == 1 {
		if d, ok := digitRunes[rs[0]]; ok {
			return d, true
		}
		return 0, false
	}
	// 纯连续数字字 → 拼接（如「一三八」）
	if onlySpokenDigits(s) {
		return concatDigitsInt(s), true
	}
	return 0, false
}

func onlySpokenDigits(s string) bool {
	for _, r := range s {
		if !isDigitRune(r) {
			return false
		}
	}
	return s != ""
}

func concatDigitsInt(s string) int64 {
	var b strings.Builder
	for _, r := range s {
		c, ok := spokenDigitToByte(r)
		if !ok {
			return 0
		}
		b.WriteByte(c)
	}
	v, err := strconv.ParseInt(b.String(), 10, 64)
	if err != nil {
		return 0
	}
	return v
}

func concatDigitsString(s string) string {
	var b strings.Builder
	for _, r := range s {
		c, ok := spokenDigitToByte(r)
		if !ok {
			return ""
		}
		b.WriteByte(c)
	}
	return b.String()
}

// --- 日期 ---

var reDateFull = regexp.MustCompile(`(?:([零一二三四五六七八九〇]{4})|(\d{4}))年([\p{Han}]+)月([\p{Han}]+)日`)

func normalizeDates(s string) string {
	return reDateFull.ReplaceAllStringFunc(s, func(match string) string {
		sub := reDateFull.FindStringSubmatch(match)
		if sub == nil {
			return match
		}
		var y int
		if sub[2] != "" {
			v, err := strconv.Atoi(sub[2])
			if err != nil {
				return match
			}
			y = v
		} else {
			v, err := spokenYearToInt(sub[1])
			if err != nil {
				return match
			}
			y = v
		}
		m, ok := parseMonthDay(sub[3], 1, 12)
		if !ok {
			return match
		}
		d, ok := parseMonthDay(sub[4], 1, 31)
		if !ok {
			return match
		}
		return fmt.Sprintf("%d年%d月%d日", y, m, d)
	})
}

func spokenYearToInt(s string) (int, error) {
	rs := []rune(strings.ReplaceAll(s, "〇", "零"))
	if len(rs) != 4 {
		return 0, errors.New("year length")
	}
	var n int
	for _, r := range rs {
		d, ok := digitRunes[r]
		if !ok {
			return 0, errors.New("year digit")
		}
		n = n*10 + int(d)
	}
	return n, nil
}

func parseMonthDay(s string, min, max int) (int, bool) {
	v, ok := chineseToInt(s)
	if !ok || v < int64(min) || v > int64(max) {
		return 0, false
	}
	return int(v), true
}

// --- 金额：元 / 块 / 毛 / 角 ---

var (
	reKuaiMao  = regexp.MustCompile(`([零一二三四五六七八九十百千万亿两]+)块([零一二三四五六七八九十百千万亿两]+)毛`)
	reYuanJiao = regexp.MustCompile(`([零一二三四五六七八九十百千万亿两]+)元([零一二三四五六七八九十百千万亿两]+)(?:角|毛)`)
	reYuanOnly = regexp.MustCompile(`([零一二三四五六七八九十百千万亿两]+)元`)
)

func normalizeMoney(s string) string {
	// 先匹配「元…角/毛」「块…毛」，再匹配单独「…元」，避免误拆「十元五角」
	s = reYuanJiao.ReplaceAllStringFunc(s, func(m string) string {
		sub := reYuanJiao.FindStringSubmatch(m)
		if sub == nil {
			return m
		}
		yuan, ok1 := chineseToInt(replaceTwo(sub[1]))
		jiao, ok2 := chineseToInt(replaceTwo(sub[2]))
		if !ok1 || !ok2 {
			return m
		}
		f := float64(yuan) + float64(jiao)/10.0
		return trimFloatMoney(f) + "元"
	})
	s = reKuaiMao.ReplaceAllStringFunc(s, func(m string) string {
		sub := reKuaiMao.FindStringSubmatch(m)
		if sub == nil {
			return m
		}
		yuan, ok1 := chineseToInt(replaceTwo(sub[1]))
		mao, ok2 := chineseToInt(replaceTwo(sub[2]))
		if !ok1 || !ok2 {
			return m
		}
		f := float64(yuan) + float64(mao)/10.0
		return trimFloatMoney(f) + "元"
	})
	s = reYuanOnly.ReplaceAllStringFunc(s, func(m string) string {
		sub := reYuanOnly.FindStringSubmatch(m)
		if sub == nil {
			return m
		}
		v, ok := chineseToInt(replaceTwo(sub[1]))
		if !ok {
			return m
		}
		return fmt.Sprintf("%d元", v)
	})
	return s
}

func trimFloatMoney(f float64) string {
	if math.Abs(f-math.Round(f)) < 1e-9 {
		return fmt.Sprintf("%.0f", f)
	}
	s := strconv.FormatFloat(f, 'f', 2, 64)
	s = strings.TrimRight(strings.TrimRight(s, "0"), ".")
	return s
}

// parseChineseDecimalString 解析中文整数或「整数点逐位小数」（如 十二点三四、一百点五）。
func parseChineseDecimalString(s string) (float64, bool) {
	s = strings.TrimSpace(replaceTwo(s))
	if s == "" {
		return 0, false
	}
	if i := strings.Index(s, "点"); i >= 0 {
		left, right := s[:i], s[i+utf8.RuneLen('点'):]
		ip, ok := chineseToInt(replaceTwo(left))
		if !ok {
			return 0, false
		}
		right = replaceTwo(right)
		var dec strings.Builder
		for _, r := range right {
			d, ok := digitRunes[r]
			if !ok {
				return 0, false
			}
			dec.WriteByte(byte('0' + d))
		}
		if dec.Len() == 0 {
			return 0, false
		}
		f, err := strconv.ParseFloat(fmt.Sprintf("%d.%s", ip, dec.String()), 64)
		return f, err == nil
	}
	v, ok := chineseToInt(s)
	if !ok {
		return 0, false
	}
	return float64(v), true
}

// --- 小数：十二点三四 → 12.34；一点二三 → 1.23 ---

var reDecimal = regexp.MustCompile(`([零一二三四五六七八九十百千万亿两]+)点([零一二三四五六七八九〇两]+)`)

func normalizeDecimals(s string) string {
	return reDecimal.ReplaceAllStringFunc(s, func(m string) string {
		sub := reDecimal.FindStringSubmatch(m)
		if sub == nil {
			return m
		}
		f, ok := parseChineseDecimalString(sub[1] + "点" + sub[2])
		if !ok {
			return m
		}
		return trimFloatMoney(f)
	})
}

// --- 百分比：百分之三十 → 30%；百分之三点一四 → 3.14% ---

var rePercentZh = regexp.MustCompile(`百分之([零一二三四五六七八九十百千万亿两]+(?:点[零一二三四五六七八九〇两]+)?)`)

func normalizePercents(s string) string {
	return rePercentZh.ReplaceAllStringFunc(s, func(m string) string {
		sub := rePercentZh.FindStringSubmatch(m)
		if sub == nil {
			return m
		}
		f, ok := parseChineseDecimalString(sub[1])
		if !ok {
			return m
		}
		return trimFloatMoney(f) + "%"
	})
}

// --- 度量单位：中文读法 + 单位 → 阿拉伯数字 + 国际符号（对齐 sherpa-onnx zh_prep 常见 SI 单位，方向相反） ---

// zhMetricUnits按中文单位字符串长度降序，避免「毫米」被拆成「毫」+「米」。
var zhMetricUnits = []struct{ zh, sym string }{
	{"千瓦时", "kWh"},
	{"平方毫米", "mm²"},
	{"平方厘米", "cm²"},
	{"平方千米", "km²"},
	{"平方米", "m²"},
	{"华氏度", "°F"},
	{"摄氏度", "℃"},
	{"毫安时", "mAh"},
	{"千赫兹", "kHz"},
	{"兆赫兹", "MHz"},
	{"吉赫兹", "GHz"},
	{"千克力", "kgf"},
	{"公里", "km"},
	{"千克", "kg"},
	{"公斤", "kg"},
	{"毫克", "mg"},
	{"千米", "km"},
	{"厘米", "cm"},
	{"毫米", "mm"},
	{"毫升", "mL"},
	{"瓦时", "Wh"},
	{"赫兹", "Hz"},
	{"千伏", "kV"},
	{"千瓦", "kW"},
	{"兆瓦", "MW"},
	{"分贝", "dB"},
	{"分钟", "min"},
	{"毫秒", "ms"},
	{"钟头", "h"},
	{"小时", "h"},
	{"秒钟", "s"},
	{"克", "g"},
	{"升", "L"},
	{"米", "m"},
	{"安", "A"},
	{"伏", "V"},
	{"瓦", "W"},
	{"秒", "s"},
	{"度", "°"},
}

var (
	reMetricUnit  *regexp.Regexp
	metricUnitSym map[string]string
)

func init() {
	metricUnitSym = make(map[string]string, len(zhMetricUnits))
	for _, u := range zhMetricUnits {
		metricUnitSym[u.zh] = u.sym
	}
	units := make([]struct{ zh, sym string }, len(zhMetricUnits))
	copy(units, zhMetricUnits)
	sort.SliceStable(units, func(i, j int) bool {
		ri, rj := []rune(units[i].zh), []rune(units[j].zh)
		if len(ri) != len(rj) {
			return len(ri) > len(rj)
		}
		return units[i].zh < units[j].zh
	})
	parts := make([]string, len(units))
	for i := range units {
		parts[i] = regexp.QuoteMeta(units[i].zh)
	}
	unitAlt := strings.Join(parts, "|")
	num := `(?:(\d+(?:\.\d+)?)|([零一二三四五六七八九十百千万亿两]+(?:点[零一二三四五六七八九〇两]+)?))`
	reMetricUnit = regexp.MustCompile(num + `(` + unitAlt + `)`)
}

func normalizeMetricUnits(s string) string {
	if reMetricUnit == nil {
		return s
	}
	return reMetricUnit.ReplaceAllStringFunc(s, func(m string) string {
		sub := reMetricUnit.FindStringSubmatch(m)
		if sub == nil {
			return m
		}
		var numStr string
		switch {
		case sub[1] != "":
			numStr = sub[1]
		case sub[2] != "":
			f, ok := parseChineseDecimalString(sub[2])
			if !ok {
				return m
			}
			numStr = trimFloatMoney(f)
		default:
			return m
		}
		sym, ok := metricUnitSym[sub[3]]
		if !ok {
			return m
		}
		return numStr + sym
	})
}

// --- 电话：连续中文数字 → 阿拉伯数字 ---

var rePhoneRun = regexp.MustCompile(`[零一二三四五六七八九幺〇]{7,}`)

func normalizePhone(s string, minLen int) string {
	return rePhoneRun.ReplaceAllStringFunc(s, func(block string) string {
		rs := []rune(block)
		if len(rs) < minLen {
			return block
		}
		out := concatDigitsString(block)
		if out == "" || len(out) != len(rs) {
			return block
		}
		return out
	})
}

// --- 含「万」「亿」的整块中文数词（如「十二万三千」「三亿五千万」） ---

var reWanYiSpan = regexp.MustCompile(`[零一二三四五六七八九十百千万亿两]+(?:万|亿)[零一二三四五六七八九十百千万亿两]*`)

func normalizeWanYiNumbers(s string) string {
	return reWanYiSpan.ReplaceAllStringFunc(s, func(m string) string {
		v, ok := chineseToInt(replaceTwo(m))
		if !ok {
			return m
		}
		return fmt.Sprintf("%d", v)
	})
}
