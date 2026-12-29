package taifex

import (
	"errors"
	"net/url"
	"regexp"
	"strconv"
	"strings"
)

const indexOptionID = "2"

var settlementRow = regexp.MustCompile(`(?i)<td[^>]*>\s*(\d{4}/\d{2}/\d{2})\s*</td>\s*<td[^>]*>\s*(\d{6}\w*)\s*</td>\s*<td[^>]*>\s*([\d,.]+)\s*</td>`)

func finalSettlementForm(first, last string) url.Values {
	return url.Values{
		"commodityIds": {indexOptionID}, "_all": {"on"},
		"start_year": {first[:4]}, "start_month": {first[5:7]},
		"end_year": {last[:4]}, "end_month": {last[5:7]},
	}
}

func ParseFinalSettlement(body []byte) ([]map[string]any, error) {
	matches := settlementRow.FindAllSubmatch(body, -1)
	if len(matches) == 0 {
		return nil, errors.New("no settlement prices in the exchange page")
	}
	rows := make([]map[string]any, 0, len(matches))
	for _, match := range matches {
		price, err := strconv.ParseFloat(strings.ReplaceAll(string(match[3]), ",", ""), 64)
		if err != nil {
			return nil, err
		}
		rows = append(rows, map[string]any{
			"date": strings.ReplaceAll(string(match[1]), "/", "-"), "expiry": string(match[2]), "price": price,
		})
	}
	return rows, nil
}
