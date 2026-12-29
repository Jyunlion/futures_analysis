package taifex

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"strings"
	"time"
)

const (
	putCallColumns = 7
	taifexDate     = "2006/01/02"
)

func putCallForm(first, last string) url.Values {
	return url.Values{"queryStartDate": {strings.ReplaceAll(first, "-", "/")}, "queryEndDate": {strings.ReplaceAll(last, "-", "/")}}
}

func ParsePutCallRatio(body []byte) ([]map[string]any, error) {
	if bytes.Contains(bytes.ToLower(body[:min(len(body), 200)]), []byte("<!doctype")) {
		return nil, errors.New("exchange returned a web page instead of CSV")
	}
	reader := csv.NewReader(bytes.NewReader(body))
	reader.FieldsPerRecord = -1
	reader.LazyQuotes = true
	records, err := reader.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(records) == 0 || len(records[0]) < putCallColumns {
		return nil, errors.New("put/call file has no header")
	}
	rows := make([]map[string]any, 0, len(records)-1)
	for _, record := range records[1:] {
		if len(record) < putCallColumns {
			return nil, fmt.Errorf("short put/call record: %v", record)
		}
		day, err := time.Parse(taifexDate, strings.TrimSpace(record[0]))
		if err != nil {
			return nil, err
		}
		row := map[string]any{"date": day.Format(time.DateOnly)}
		for name, index := range map[string]int{"put_volume": 1, "call_volume": 2, "put_open_interest": 4, "call_open_interest": 5} {
			value, err := strconv.ParseFloat(strings.TrimSpace(record[index]), 64)
			if err != nil {
				return nil, fmt.Errorf("%s on %s: %w", name, record[0], err)
			}
			row[name] = value
		}
		rows = append(rows, row)
	}
	return rows, nil
}
