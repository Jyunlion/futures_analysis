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

func (c *Client) Fetch(ctx context.Context, q Query) ([]byte, error) {
	return c.HTTP.Fetch(ctx, q.Dataset, func(ctx context.Context) (*http.Request, error) {
		params := url.Values{"dataset": {q.Dataset}}
		for name, value := range map[string]string{"data_id": q.DataID, "start_date": q.Start, "end_date": q.End} {
			if value != "" {
				params.Set(name, value)
			}
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"?"+params.Encode(), nil)
		if err == nil && c.Token != "" {
			req.Header.Set("Authorization", "Bearer "+c.Token)
		}
		return req, err
	})
}

func Parse(body []byte) ([]map[string]any, error) {
	var parsed struct {
		Status int              `json:"status"`
		Msg    string           `json:"msg"`
		Data   []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}
	if parsed.Status != http.StatusOK || parsed.Data == nil {
		return nil, fmt.Errorf("remote reported status %d: %s", parsed.Status, parsed.Msg)
	}
	return parsed.Data, nil
}
