//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

package common

import (
	"math"
	"strconv"
	"strings"
)

// PyFloat64 is a float64 that serializes to JSON using the same format as Python's json.dumps.
// Python prints the shortest digits that round-trip (repr), in positional form with a
// trailing ".0" for whole numbers, and in exponent form only when the decimal exponent
// is below -4 or at least 16 (1e-05, 1e+16).
type PyFloat64 float64

// MarshalJSON implements the json.Marshaler interface for PyFloat64.
// NaN and infinities have no JSON form and are returned as Go formats them,
// so json.Marshal reports them as an error.
func (f PyFloat64) MarshalJSON() ([]byte, error) {
	v := float64(f)
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return []byte(strconv.FormatFloat(v, 'g', -1, 64)), nil
	}
	if abs := math.Abs(v); abs != 0 && (abs < 1e-4 || abs >= 1e16) {
		return []byte(strconv.FormatFloat(v, 'e', -1, 64)), nil
	}
	s := strconv.FormatFloat(v, 'f', -1, 64)
	if !strings.Contains(s, ".") {
		s += ".0"
	}
	return []byte(s), nil
}

// ConvertFloatsToPyFormat recursively converts all float64 values in nested
// map[string]interface{} and []interface{} structures to PyFloat64, ensuring
// Python-compatible JSON serialization. Typed float slices ([]float64,
// []float32, and their nested variants) are also handled so common vector
// payload shapes don't fall through to Go's default float formatting.
func ConvertFloatsToPyFormat(v interface{}) interface{} {
	switch val := v.(type) {
	case float64:
		return PyFloat64(val)
	case float32:
		return PyFloat64(val)
	case map[string]interface{}:
		result := make(map[string]interface{}, len(val))
		for k, v2 := range val {
			result[k] = ConvertFloatsToPyFormat(v2)
		}
		return result
	case []interface{}:
		result := make([]interface{}, len(val))
		for i, item := range val {
			result[i] = ConvertFloatsToPyFormat(item)
		}
		return result
	case []map[string]interface{}:
		result := make([]map[string]interface{}, len(val))
		for i, item := range val {
			result[i] = ConvertFloatsToPyFormat(item).(map[string]interface{})
		}
		return result
	case []float64:
		result := make([]PyFloat64, len(val))
		for i, f := range val {
			result[i] = PyFloat64(f)
		}
		return result
	case []float32:
		result := make([]PyFloat64, len(val))
		for i, f := range val {
			result[i] = PyFloat64(f)
		}
		return result
	case [][]float64:
		result := make([][]PyFloat64, len(val))
		for i, inner := range val {
			converted := ConvertFloatsToPyFormat(inner).([]PyFloat64)
			result[i] = converted
		}
		return result
	case [][]float32:
		result := make([][]PyFloat64, len(val))
		for i, inner := range val {
			converted := ConvertFloatsToPyFormat(inner).([]PyFloat64)
			result[i] = converted
		}
		return result
	default:
		return v
	}
}

// PairwiseSum returns the sum of xs using numpy's float64 pairwise summation
// (pairwise_sum in numpy/_core/src/umath/loops_utils.h.src), so results match
// numpy.sum() bit for bit: a plain loop below 8 elements, eight interleaved
// accumulators up to 128 elements, and a recursive split (rounded down to a
// multiple of 8) above that.
//
// Empty input returns 0.
func PairwiseSum(xs []float64) float64 {
	n := len(xs)
	if n < 8 {
		sum := 0.0
		for _, x := range xs {
			sum += x
		}
		return sum
	}
	if n <= 128 {
		var r [8]float64
		copy(r[:], xs[:8])
		i := 8
		for ; i < n-n%8; i += 8 {
			for j := range r {
				r[j] += xs[i+j]
			}
		}
		sum := ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
		for ; i < n; i++ {
			sum += xs[i]
		}
		return sum
	}
	n2 := n / 2
	n2 -= n2 % 8
	return PairwiseSum(xs[:n2]) + PairwiseSum(xs[n2:])
}

// GetInt returns the int behind a value and whether it was a number at all.
// Callers read values that come from config files, JSON decoding, or a document
// engine row â€” the last two hand numbers back as int, int32, int64, float32 or
// float64 depending on the encoder and the driver, so all of them are accepted.
func GetInt(value interface{}) (int, bool) {
	switch v := value.(type) {
	case int:
		return v, true
	case int32:
		return int(v), true
	case int64:
		return int(v), true
	case float32:
		return int(v), true
	case float64:
		return int(v), true
	default:
		return 0, false
	}
}

// CoalesceInt returns *val if val is non-nil and positive; otherwise returns
// defaultVal. It is useful for optional int parameters (e.g. pagination)
// where nil or a value <= 0 means "use the default".
func CoalesceInt(val *int, defaultVal int) int {
	if val != nil && *val > 0 {
		return *val
	}
	return defaultVal
}

// IsZeroVector reports whether every element of v is zero. An empty or nil
// slice is considered a zero vector.
func IsZeroVector(v []float64) bool {
	for _, x := range v {
		if x != 0 {
			return false
		}
	}
	return true
}

func AlmostEqual64(a, b float64) bool {
	const epsilon = 1e-9
	return math.Abs(a-b) <= epsilon
}
