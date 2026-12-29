package taifex

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"

	"github.com/jyunlion/futures_analysis/ingest/internal/polite"
)

type Client struct {
	BaseURL string
	HTTP    *polite.Client
}

type Report struct {
	Path      string
	Extension string
	Form      func(first, last string) url.Values
	Parse     func(body []byte) ([]map[string]any, error)
}

func ReportNamed(name string) (Report, error) {
	switch name {
	case "put_call_ratio":
		return Report{Path: "/3/pcRatioDown", Extension: "csv", Form: putCallForm, Parse: ParsePutCallRatio}, nil
	case "futures_daily_market":
		return Report{Path: "/3/futDataDown", Extension: "csv", Form: futuresMarketForm, Parse: ParseFuturesMarket}, nil
	case "option_final_settlement":
		return Report{Path: "/5/optIndxFSP", Extension: "html", Form: finalSettlementForm, Parse: ParseFinalSettlement}, nil
	}
	return Report{}, fmt.Errorf("unknown exchange report %q", name)
}

func (c *Client) Fetch(ctx context.Context, report Report, first, last string) ([]byte, error) {
	form := report.Form(first, last).Encode()
	return c.HTTP.Fetch(ctx, report.Path, func(ctx context.Context) (*http.Request, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+report.Path, strings.NewReader(form))
		if err == nil {
			req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
		}
		return req, err
	})
}
