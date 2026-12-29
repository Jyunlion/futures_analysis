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
	rows, err := Convert(sample, []map[string]any{{"date": "2024-01-02", "max": 17878.5, "volume": 7.0, "extra": 1.0}})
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

func TestConvertRejectsSchemaDrift(t *testing.T) {
	for name, row := range map[string]map[string]any{
		"missing column": {"date": "2024-01-02", "volume": 7.0},
		"bad date":       {"date": "2024/01/02", "max": 1.0, "volume": 7.0},
		"fractional int": {"date": "2024-01-02", "max": 1.0, "volume": 7.5},
	} {
		if _, err := Convert(sample, []map[string]any{row}); err == nil {
			t.Errorf("%s: expected an error", name)
		}
	}
}
