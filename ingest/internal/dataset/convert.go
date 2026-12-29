package dataset

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/parquet-go/parquet-go"
)

type Column struct {
	Source string `json:"source"`
	Name   string `json:"name"`
	Type   string `json:"type"`
}

type Contract struct {
	Name    string   `json:"name"`
	Key     []string `json:"key"`
	Columns []Column `json:"columns"`
}

func LoadContract(dir, name string) (Contract, error) {
	var contract Contract
	raw, err := os.ReadFile(filepath.Join(dir, name+".json"))
	if err != nil {
		return contract, err
	}
	return contract, json.Unmarshal(raw, &contract)
}

func Decode(contract Contract, body []byte) ([]map[string]any, error) {
	var envelope struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(body, &envelope); err != nil {
		return nil, err
	}
	return Convert(contract, envelope.Data)
}

func Convert(contract Contract, sources []map[string]any) ([]map[string]any, error) {
	rows := make([]map[string]any, 0, len(sources))
	for index, source := range sources {
		row := make(map[string]any, len(contract.Columns))
		for _, column := range contract.Columns {
			value, err := convert(column, source[column.Source])
			if err != nil {
				return nil, fmt.Errorf("%s row %d: %w", contract.Name, index, err)
			}
			row[column.Name] = value
		}
		rows = append(rows, row)
	}
	return rows, nil
}

func convert(column Column, value any) (any, error) {
	switch column.Type {
	case "string":
		text, ok := value.(string)
		if !ok {
			return nil, fmt.Errorf("column %s: want string, got %T", column.Source, value)
		}
		if column.Name == "date" {
			if _, err := time.Parse(time.DateOnly, text); err != nil {
				return nil, fmt.Errorf("column date: %w", err)
			}
		}
		return text, nil
	case "float64", "int64":
		number, ok := value.(float64)
		if !ok {
			return nil, fmt.Errorf("column %s: want number, got %T", column.Source, value)
		}
		if column.Type == "float64" {
			return number, nil
		}
		if number != math.Trunc(number) {
			return nil, fmt.Errorf("column %s: want integer, got %v", column.Source, number)
		}
		return int64(number), nil
	}
	return nil, fmt.Errorf("column %s: unknown type %s", column.Name, column.Type)
}

func Encode(contract Contract, rows []map[string]any) ([]byte, error) {
	group := parquet.Group{}
	for _, column := range contract.Columns {
		switch column.Type {
		case "string":
			group[column.Name] = parquet.String()
		case "float64":
			group[column.Name] = parquet.Leaf(parquet.DoubleType)
		case "int64":
			group[column.Name] = parquet.Int(64)
		default:
			return nil, fmt.Errorf("unknown type %s", column.Type)
		}
	}
	var out bytes.Buffer
	writer := parquet.NewGenericWriter[map[string]any](&out, parquet.NewSchema(contract.Name, group), parquet.Compression(&parquet.Zstd))
	if _, err := writer.Write(rows); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}
