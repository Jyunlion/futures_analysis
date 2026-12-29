package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/jyunlion/futures_analysis/ingest/internal/dataset"
	"github.com/jyunlion/futures_analysis/ingest/internal/finmind"
	"github.com/jyunlion/futures_analysis/ingest/internal/store"
)

type source struct {
	Name       string `json:"name"`
	Remote     string `json:"remote"`
	DataID     string `json:"data_id"`
	Contract   string `json:"contract"`
	StartYear  int    `json:"start_year"`
	ChunkYears int    `json:"chunk_years"`
}

type config struct {
	BaseURL            string   `json:"base_url"`
	MinIntervalMS      int      `json:"min_interval_ms"`
	BlockedWaitSeconds int      `json:"blocked_wait_seconds"`
	MaxBlockedWaits    int      `json:"max_blocked_waits"`
	Datasets           []source `json:"datasets"`
}

func main() {
	configPath := flag.String("config", "../config/datasets.json", "dataset list")
	contracts := flag.String("contracts", "../contracts", "column contracts")
	data := flag.String("data", "../data", "output directory")
	backup := flag.String("backup", "", "second copy of raw responses")
	through := flag.String("through", "", "last date to fetch, default yesterday in Taipei")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, *configPath, *contracts, *data, *backup, *through); err != nil {
		slog.Error("ingest failed", "error", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, configPath, contracts, data, backup, through string) error {
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return err
	}
	var cfg config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return err
	}
	if through == "" {
		through = time.Now().In(time.FixedZone("Asia/Taipei", 8*3600)).AddDate(0, 0, -1).Format(time.DateOnly)
	}
	end, err := time.Parse(time.DateOnly, through)
	if err != nil {
		return err
	}
	archive, err := store.Open(filepath.Join(data, "raw"), backup)
	if err != nil {
		return err
	}
	client := &finmind.Client{
		BaseURL: cfg.BaseURL, Token: os.Getenv("FINMIND_TOKEN"), HTTP: &http.Client{Timeout: 2 * time.Minute},
		MinInterval:     time.Duration(cfg.MinIntervalMS) * time.Millisecond,
		BlockedWait:     time.Duration(cfg.BlockedWaitSeconds) * time.Second,
		MaxBlockedWaits: cfg.MaxBlockedWaits, Sleep: finmind.SleepContext,
	}
	for _, src := range cfg.Datasets {
		if err := ingest(ctx, client, archive, src, contracts, data, end); err != nil {
			return fmt.Errorf("%s: %w", src.Name, err)
		}
	}
	return nil
}

func ingest(ctx context.Context, client *finmind.Client, archive *store.Store, src source, contracts, data string, end time.Time) error {
	contract, err := dataset.LoadContract(contracts, src.Contract)
	if err != nil {
		return err
	}
	if src.ChunkYears < 1 {
		return fmt.Errorf("chunk_years must be at least 1, got %d", src.ChunkYears)
	}
	var rows []map[string]any
	for year := src.StartYear; year <= end.Year(); year += src.ChunkYears {
		lastYear := year + src.ChunkYears - 1
		through := min(fmt.Sprintf("%d-12-31", lastYear), end.Format(time.DateOnly))
		key := fmt.Sprintf("%s/%s.json.gz", src.Name, chunkLabel(year, lastYear))
		if !archive.IsComplete(key, through) {
			body, count, err := client.Fetch(ctx, finmind.Query{Dataset: src.Remote, DataID: src.DataID, Start: fmt.Sprintf("%d-01-01", year), End: through})
			if err != nil {
				return err
			}
			if err := archive.Save(key, through, body, count); err != nil {
				return err
			}
			slog.Info("fetched", "dataset", src.Name, "year", year, "rows", count)
		}
		body, err := archive.Load(key)
		if err != nil {
			return err
		}
		chunk, err := dataset.Decode(contract, body)
		if err != nil {
			return err
		}
		rows = append(rows, chunk...)
	}
	encoded, err := dataset.Encode(contract, rows)
	if err != nil {
		return err
	}
	return store.WriteAtomic(filepath.Join(data, "bronze", src.Name+".parquet"), encoded)
}

func chunkLabel(first, last int) string {
	if first == last {
		return fmt.Sprint(first)
	}
	return fmt.Sprintf("%d-%d", first, last)
}
