package finmind

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"

	"github.com/jyunlion/futures_analysis/ingest/internal/polite"
)

type Client struct {
	BaseURL string
	Token   string
	HTTP    *polite.Client
}

type Query struct {
	Dataset string
	DataID  string
	Start   string
	End     string
}

type envelope struct {
	Status int               `json:"status"`
	Msg    string            `json:"msg"`
	Data   []json.RawMessage `json:"data"`
}

func (c *Client) Fetch(ctx context.Context, q Query) ([]byte, int, error) {
	body, err := c.HTTP.Fetch(ctx, q.Dataset, func(ctx context.Context) (*http.Request, error) {
		params := url.Values{"dataset": {q.Dataset}, "start_date": {q.Start}, "end_date": {q.End}}
		if q.DataID != "" {
			params.Set("data_id", q.DataID)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"?"+params.Encode(), nil)
		if err == nil && c.Token != "" {
			req.Header.Set("Authorization", "Bearer "+c.Token)
		}
		return req, err
	})
	if err != nil {
		return nil, 0, err
	}
	rows, err := countRows(body)
	return body, rows, err
}

func countRows(body []byte) (int, error) {
	var parsed envelope
	if err := json.Unmarshal(body, &parsed); err != nil {
		return 0, fmt.Errorf("decode response: %w", err)
	}
	if parsed.Status != http.StatusOK || parsed.Data == nil {
		return 0, fmt.Errorf("remote reported status %d: %s", parsed.Status, parsed.Msg)
	}
	return len(parsed.Data), nil
}
