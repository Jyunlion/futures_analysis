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

	"golang.org/x/text/encoding/traditionalchinese"
)

var (
	marketNumbers = map[string]string{
		"open": "開盤價", "high": "最高價", "low": "最低價", "close": "收盤價", "volume": "成交量",
		"settlement": "結算價", "open_interest": "未沖銷契約數", "best_bid": "最後最佳買價", "best_ask": "最後最佳賣價",
	}
	marketSessions = map[string]string{"": "position", "一般": "position", "盤後": "after_market"}
)

func futuresMarketForm(first, last string) url.Values {
	return url.Values{
		"down_type": {"1"}, "commodity_id": {"all"},
		"queryStartDate": {strings.ReplaceAll(first, "-", "/")}, "queryEndDate": {strings.ReplaceAll(last, "-", "/")},
	}
}

func ParseFuturesMarket(body []byte) ([]map[string]any, error) {
	decoded, err := traditionalchinese.Big5.NewDecoder().Bytes(body)
	if err != nil {
		return nil, err
	}
	reader := csv.NewReader(bytes.NewReader(decoded))
	reader.FieldsPerRecord = -1
	reader.LazyQuotes = true
	records, err := reader.ReadAll()
	if err != nil {
		return nil, err
	}
	if len(records) == 0 || strings.TrimSpace(records[0][0]) != "交易日期" {
		return nil, errors.New("exchange did not return a market file")
	}
	position := map[string]int{}
	for index, name := range records[0] {
		position[strings.TrimSpace(name)] = index
	}
	for _, name := range marketNumbers {
		if _, ok := position[name]; !ok {
			return nil, fmt.Errorf("market file has no column %s", name)
		}
	}
	rows := make([]map[string]any, 0, len(records)-1)
	for _, record := range records[1:] {
		row, err := marketRow(record, position)
		if err != nil {
			return nil, fmt.Errorf("record %v: %w", record, err)
		}
		if row != nil {
			rows = append(rows, row)
		}
	}
	return rows, nil
}

func marketRow(record []string, position map[string]int) (map[string]any, error) {
	cell := func(name string) string {
		index, ok := position[name]
		if !ok || index >= len(record) {
			return ""
		}
		return strings.TrimSpace(record[index])
	}
	month := cell("到期月份(週別)")
	if strings.Contains(month, "/") {
		return nil, nil
	}
	day, err := time.Parse(taifexDate, cell("交易日期"))
	if err != nil {
		return nil, err
	}
	session, ok := marketSessions[cell("交易時段")]
	if !ok {
		return nil, fmt.Errorf("unknown session %q", cell("交易時段"))
	}
	row := map[string]any{"date": day.Format(time.DateOnly), "futures_id": cell("契約"), "contract_month": month, "session": session}
	for name, header := range marketNumbers {
		text := cell(header)
		if text == "" || text == "-" {
			row[name] = 0.0
			continue
		}
		value, err := strconv.ParseFloat(text, 64)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		row[name] = value
	}
	return row, nil
}
