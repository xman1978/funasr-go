package speaker

import (
	"fmt"
	"math"
)

// OnlineCluster 对归一化后的声纹向量做增量余弦聚类（每段音频任务应使用新实例）。
type OnlineCluster struct {
	threshold float32
	alpha     float64 // 匹配后质心更新：cent = normalize((1-a)*cent + a*emb)

	centroids [][]float32
	ids       []string
	next      int
}

// NewOnlineCluster threshold 为余弦相似度下限（0~1），高于即判为同一说话人。
func NewOnlineCluster(similarityMin float32, updateEMA float64) *OnlineCluster {
	if similarityMin <= 0 || similarityMin > 1 {
		similarityMin = 0.72
	}
	if updateEMA <= 0 || updateEMA > 1 {
		updateEMA = 0.65
	}
	return &OnlineCluster{threshold: similarityMin, alpha: updateEMA}
}

// Assign 对 L2 归一化向量返回说话人标签 speaker01、speaker02…（若 v 维数为 0 返回空字符串）。
func (c *OnlineCluster) Assign(v []float32) string {
	if c == nil || len(v) == 0 {
		return ""
	}
	vn := l2NormalizeCopy(v)
	if vn == nil {
		return ""
	}
	for i := range c.centroids {
		if cosineSim(vn, c.centroids[i]) >= c.threshold {
			c.centroids[i] = mergeCentroid(c.centroids[i], vn, c.alpha)
			return c.ids[i]
		}
	}
	c.next++
	id := fmt.Sprintf("Speaker%02d", c.next)
	c.ids = append(c.ids, id)
	c.centroids = append(c.centroids, vn)
	return id
}

func mergeCentroid(old, new []float32, alpha float64) []float32 {
	if len(old) != len(new) {
		return append([]float32(nil), new...)
	}
	a := float32(alpha)
	oma := float32(1 - alpha)
	out := make([]float32, len(old))
	for i := range old {
		out[i] = oma*old[i] + a*new[i]
	}
	return l2NormalizeCopy(out)
}

func l2NormalizeCopy(v []float32) []float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s < 1e-12 {
		return nil
	}
	inv := float32(1 / math.Sqrt(s))
	out := make([]float32, len(v))
	for i := range v {
		out[i] = v[i] * inv
	}
	return out
}

func cosineSim(a, b []float32) float32 {
	if len(a) != len(b) || len(a) == 0 {
		return -1
	}
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return float32(dot)
}
