package polite

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"time"
)

var ErrBlocked = errors.New("remote keeps refusing requests")

type Client struct {
	HTTP            *http.Client
	MinInterval     time.Duration
	BlockedWait     time.Duration
	MaxBlockedWaits int
	Sleep           func(ctx context.Context, d time.Duration) error
	last            time.Time
}

type RequestBuilder func(ctx context.Context) (*http.Request, error)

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

func (c *Client) Fetch(ctx context.Context, label string, build RequestBuilder) ([]byte, error) {
	const maxTransientFailures = 4
	blocked, transient := 0, 0
	for {
		if wait := c.MinInterval - time.Since(c.last); !c.last.IsZero() && wait > 0 {
			if err := c.Sleep(ctx, wait); err != nil {
				return nil, err
			}
		}
		c.last = time.Now()
		body, status, retryAfter, err := c.once(ctx, build)
		switch {
		case err == nil && status == http.StatusOK:
			return body, nil
		case ctx.Err() != nil:
			return nil, ctx.Err()
		case isBlocked(status):
			blocked++
			if blocked > c.MaxBlockedWaits {
				return nil, fmt.Errorf("%s: status %d: %w: %.300s", label, status, ErrBlocked, body)
			}
			wait := max(c.BlockedWait, retryAfter)
			slog.Warn("blocked by remote, waiting", "dataset", label, "status", status, "wait", wait, "message", fmt.Sprintf("%.300s", body))
			if err := c.Sleep(ctx, wait); err != nil {
				return nil, err
			}
		case err != nil || status >= 500:
			transient++
			if transient > maxTransientFailures {
				return nil, fmt.Errorf("%s: status %d after retries: %v", label, status, err)
			}
			if err := c.Sleep(ctx, time.Duration(1<<transient)*5*time.Second); err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("%s: unexpected status %d: %.200s", label, status, body)
		}
	}
}

func (c *Client) once(ctx context.Context, build RequestBuilder) ([]byte, int, time.Duration, error) {
	req, err := build(ctx)
	if err != nil {
		return nil, 0, 0, err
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
