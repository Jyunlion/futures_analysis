package finmind

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/jyunlion/futures_analysis/ingest/internal/polite"
)

func newClient(url string, slept *[]time.Duration) *Client {
	return &Client{BaseURL: url, HTTP: &polite.Client{HTTP: http.DefaultClient, BlockedWait: time.Minute, MaxBlockedWaits: 2,
		Sleep: func(_ context.Context, d time.Duration) error { *slept = append(*slept, d); return nil }}}
}

func TestFetchWaitsWhenBlockedThenSucceeds(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		if calls == 1 {
			w.Header().Set("Retry-After", "120")
			w.WriteHeader(http.StatusPaymentRequired)
			return
		}
		_, _ = w.Write([]byte(`{"status":200,"msg":"success","data":[{"a":1},{"a":2}]}`))
	}))
	defer server.Close()
	var slept []time.Duration
	_, rows, err := newClient(server.URL, &slept).Fetch(context.Background(), Query{Dataset: "x"})
	if err != nil || rows != 2 {
		t.Fatalf("rows=%d err=%v", rows, err)
	}
	if len(slept) != 1 || slept[0] != 2*time.Minute {
		t.Fatalf("expected one 2m wait, got %v", slept)
	}
}

func TestFetchStopsAfterRepeatedBlocks(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer server.Close()
	var slept []time.Duration
	_, _, err := newClient(server.URL, &slept).Fetch(context.Background(), Query{Dataset: "x"})
	if !errors.Is(err, polite.ErrBlocked) || calls != 3 {
		t.Fatalf("calls=%d err=%v", calls, err)
	}
}

func TestFetchRejectsErrorEnvelope(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status":400,"msg":"level"}`))
	}))
	defer server.Close()
	var slept []time.Duration
	if _, _, err := newClient(server.URL, &slept).Fetch(context.Background(), Query{Dataset: "x"}); err == nil {
		t.Fatal("expected an error")
	}
}
