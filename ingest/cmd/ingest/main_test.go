package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestChunksCoverEveryDayOnce(t *testing.T) {
	end := time.Date(2026, 3, 10, 0, 0, 0, 0, time.UTC)
	months, err := chunksOf(source{StartYear: 2026, ChunkMonths: 1}, end)
	if err != nil {
		t.Fatal(err)
	}
	want := []chunk{{"", "2026-01", "2026-01-01", "2026-01-31"}, {"", "2026-02", "2026-02-01", "2026-02-28"}, {"", "2026-03", "2026-03-01", "2026-03-10"}}
	if fmt.Sprint(months) != fmt.Sprint(want) {
		t.Fatalf("got %v", months)
	}
	years, err := chunksOf(source{StartYear: 2020, ChunkYears: 5}, end)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(years) != fmt.Sprint([]chunk{{"", "2020-2024", "2020-01-01", "2024-12-31"}, {"", "2025-2029", "2025-01-01", "2026-03-10"}}) {
		t.Fatalf("got %v", years)
	}
	if _, err := chunksOf(source{StartYear: 2020}, end); err == nil {
		t.Fatal("expected an error without a chunk size")
	}
}

func TestPartitionedDatasetResumesWithoutNewRequests(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		_, _ = fmt.Fprintf(w, `{"status":200,"data":[{"date":%q}]}`, r.URL.Query().Get("start_date"))
	}))
	defer server.Close()
	dir := t.TempDir()
	config := filepath.Join(dir, "datasets.json")
	write(t, config, fmt.Sprintf(`{"base_url":%q,"datasets":[{"name":"parts","provider":"finmind","contract":"day","start_year":2026,"chunk_months":1,"partitioned":true,"each_id":{"file":"ids.json","column":"stock_id","pattern":"^2330$"}}]}`, server.URL))
	write(t, filepath.Join(dir, "ids.json"), `[{"stock_id":"2330"},{"stock_id":"0050"}]`)
	write(t, filepath.Join(dir, "day.json"), `{"name":"day","columns":[{"source":"date","name":"date","type":"string"}]}`)
	for range 2 {
		if err := run(context.Background(), config, dir, dir, "", "2026-02-10"); err != nil {
			t.Fatal(err)
		}
	}
	if calls != 2 {
		t.Fatalf("expected 2 requests, got %d", calls)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "bronze", "parts", "2330", "*.parquet"))
	if len(files) != 2 {
		t.Fatalf("expected 2 partitions, got %v", files)
	}
}

func TestEachMatchingIDGetsItsOwnChunks(t *testing.T) {
	ids, err := matchingIDs([]map[string]any{{"code": "CDF"}, {"code": "CAF"}, {"code": "CDF"}, {"code": "CD1"}}, "code", "^[A-Z]{3}$")
	if err != nil {
		t.Fatal(err)
	}
	parts := forEachID([]chunk{{"", "2010-2029", "2010-01-01", "2026-01-01"}}, ids)
	if len(parts) != 2 || parts[0].dataID != "CAF" || parts[1].label != "CDF/2010-2029" {
		t.Fatalf("got %v", parts)
	}
	if _, err := matchingIDs(nil, "code", "x"); err == nil {
		t.Fatal("expected an error without matches")
	}
}

func TestOneFailingProviderDoesNotStopTheOther(t *testing.T) {
	var finished []string
	err := eachProvider([]source{{Name: "a", Provider: "x"}, {Name: "b", Provider: "x"}, {Name: "c", Provider: "y"}}, func(src source) error {
		if src.Provider == "x" {
			return errors.New("blocked")
		}
		finished = append(finished, src.Name)
		return nil
	})
	if err == nil || fmt.Sprint(finished) != "[c]" {
		t.Fatalf("finished=%v err=%v", finished, err)
	}
}

func write(t *testing.T, path, body string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}
