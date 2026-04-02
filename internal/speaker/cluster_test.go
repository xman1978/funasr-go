package speaker

import (
	"math"
	"testing"
)

func TestOnlineClusterAssign(t *testing.T) {
	c := NewOnlineCluster(0.99, 0.5)
	a := []float32{1, 0, 0}
	b := []float32{0.99, 0.01, 0}
	cent := []float32{0, 1, 0}
	if c.Assign(a) != "speaker01" {
		t.Fatal()
	}
	if c.Assign(b) != "speaker01" {
		t.Fatal("b should match a")
	}
	if c.Assign(cent) != "speaker02" {
		t.Fatal("orthogonal should be new speaker")
	}
}

func TestCosineSim(t *testing.T) {
	a := l2NormalizeCopy([]float32{3, 4, 0})
	b := l2NormalizeCopy([]float32{3, 4, 0})
	if math.Abs(float64(cosineSim(a, b))-1) > 1e-5 {
		t.Fatal(cosineSim(a, b))
	}
}
