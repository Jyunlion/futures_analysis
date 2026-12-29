package dataset

import (
	"bytes"
	"testing"

	"github.com/parquet-go/parquet-go"
)

var sample = Contract{Name: "sample", Columns: []Column{
	{Source: "date", Name: "date", Type: "string"},
	{Source: "max", Name: "high", Type: "float64"},
	{Source: "volume", Name: "volume", Type: "int64"},
}}

func TestRoundTrip(t *testing.T) {
	rows, err := Decode(sample, []byte(`{"data":[{"date":"2024-01-02","max":17878.5,"volume":7,"extra":1}]}`))
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := Encode(sample, rows)
	if err != nil {
		t.Fatal(err)
	}
	type record struct {
		Date   string  `parquet:"date"`
		High   float64 `parquet:"high"`
		Volume int64   `parquet:"volume"`
	}
	decoded, err := parquet.Read[record](bytes.NewReader(encoded), int64(len(encoded)))
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded) != 1 || decoded[0] != (record{"2024-01-02", 17878.5, 7}) {
		t.Fatalf("unexpected rows %+v", decoded)
	}
}

func TestDecodeRejectsSchemaDrift(t *testing.T) {
	for name, body := range map[string]string{
		"missing column": `{"data":[{"date":"2024-01-02","volume":7}]}`,
		"bad date":       `{"data":[{"date":"2024/01/02","max":1,"volume":7}]}`,
		"fractional int": `{"data":[{"date":"2024-01-02","max":1,"volume":7.5}]}`,
	} {
		if _, err := Decode(sample, []byte(body)); err == nil {
			t.Errorf("%s: expected an error", name)
		}
	}
}
