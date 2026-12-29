package finmind

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"strconv"
	"time"
)

var ErrBlocked = errors.New("remote keeps refusing requests")

type Sleeper func(ctx context.Context, d time.Duration) error

type Client struct {
	BaseURL         string
	Token           string
	HTTP            *http.Client
	MinInterval     time.Duration
	BlockedWait     time.Duration
	MaxBlockedWaits int
	Sleep           Sleeper
	last            time.Time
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

func SleepContext(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func (c *Client) Fetch(ctx context.Context, q Query) ([]byte, int, error) {
	const maxTransientFailures = 4
	blocked, transient := 0, 0
	for {
		if wait := c.MinInterval - time.Since(c.last); !c.last.IsZero() && wait > 0 {
			if err := c.Sleep(ctx, wait); err != nil {
				return nil, 0, err
			}
		}
		c.last = time.Now()
		body, status, retryAfter, err := c.once(ctx, q)
		switch {
		case err == nil && status == http.StatusOK:
			rows, parseErr := countRows(body)
			return body, rows, parseErr
		case ctx.Err() != nil:
			return nil, 0, ctx.Err()
		case isBlocked(status):
			blocked++
			if blocked > c.MaxBlockedWaits {
				return nil, 0, fmt.Errorf("%s: status %d: %w", q.Dataset, status, ErrBlocked)
			}
			wait := max(c.BlockedWait, retryAfter)
			slog.Warn("blocked by remote, waiting", "dataset", q.Dataset, "status", status, "wait", wait)
			if err := c.Sleep(ctx, wait); err != nil {
				return nil, 0, err
			}
		case err != nil || status >= 500:
			transient++
			if transient > maxTransientFailures {
				return nil, 0, fmt.Errorf("%s: status %d after retries: %v", q.Dataset, status, err)
			}
			if err := c.Sleep(ctx, time.Duration(1<<transient)*5*time.Second); err != nil {
				return nil, 0, err
			}
		default:
			return nil, 0, fmt.Errorf("%s: unexpected status %d: %.200s", q.Dataset, status, body)
		}
	}
}

func (c *Client) once(ctx context.Context, q Query) ([]byte, int, time.Duration, error) {
	params := url.Values{"dataset": {q.Dataset}, "start_date": {q.Start}, "end_date": {q.End}}
	if q.DataID != "" {
		params.Set("data_id", q.DataID)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.BaseURL+"?"+params.Encode(), nil)
	if err != nil {
		return nil, 0, 0, err
	}
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(resp.Body)
	seconds, _ := strconv.Atoi(resp.Header.Get("Retry-After"))
	return body, resp.StatusCode, time.Duration(seconds) * time.Second, err
}

func isBlocked(status int) bool {
	return status == http.StatusPaymentRequired || status == http.StatusForbidden || status == http.StatusTooManyRequests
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
