package finmind

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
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
	body, err := newClient(server.URL, &slept).Fetch(context.Background(), Query{Dataset: "x"})
	if err != nil {
		t.Fatal(err)
	}
	if rows, err := Parse(body); err != nil || len(rows) != 2 {
		t.Fatalf("rows=%v err=%v", rows, err)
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
		_, _ = w.Write([]byte("hourly quota reached"))
	}))
	defer server.Close()
	var slept []time.Duration
	_, err := newClient(server.URL, &slept).Fetch(context.Background(), Query{Dataset: "x"})
	if !errors.Is(err, polite.ErrBlocked) || calls != 3 {
		t.Fatalf("calls=%d err=%v", calls, err)
	}
	if !strings.Contains(err.Error(), "hourly quota reached") {
		t.Fatalf("expected the remote explanation, got %v", err)
	}
}

func TestParseRejectsErrorEnvelope(t *testing.T) {
	if _, err := Parse([]byte(`{"status":400,"msg":"level"}`)); err == nil {
		t.Fatal("expected an error")
	}
}
