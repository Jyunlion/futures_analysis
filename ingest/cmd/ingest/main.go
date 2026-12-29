package main

import (
	"context"
	"encoding/json"
	"errors"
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
	"github.com/jyunlion/futures_analysis/ingest/internal/polite"
	"github.com/jyunlion/futures_analysis/ingest/internal/store"
	"github.com/jyunlion/futures_analysis/ingest/internal/taifex"
)

const (
	finmindProvider = "finmind"
	taifexProvider  = "taifex"
)

type source struct {
	Name        string  `json:"name"`
	Remote      string  `json:"remote"`
	DataID      string  `json:"data_id"`
	Contract    string  `json:"contract"`
	StartYear   int     `json:"start_year"`
	ChunkYears  int     `json:"chunk_years"`
	ChunkMonths int     `json:"chunk_months"`
	Partitioned bool    `json:"partitioned"`
	Provider    string  `json:"provider"`
	EachID      *idList `json:"each_id"`
}

type idList struct {
	Remote  string `json:"remote"`
	File    string `json:"file"`
	Column  string `json:"column"`
	Pattern string `json:"pattern"`
}

type config struct {
	BaseURL            string   `json:"base_url"`
	TaifexURL          string   `json:"taifex_url"`
	FinmindIntervalMS  int      `json:"finmind_interval_ms"`
	TaifexIntervalMS   int      `json:"taifex_interval_ms"`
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
	newHTTP := func(intervalMS int) *polite.Client {
		return &polite.Client{
			HTTP:            &http.Client{Timeout: 2 * time.Minute},
			MinInterval:     time.Duration(intervalMS) * time.Millisecond,
			BlockedWait:     time.Duration(cfg.BlockedWaitSeconds) * time.Second,
			MaxBlockedWaits: cfg.MaxBlockedWaits, Sleep: polite.SleepContext,
		}
	}
	client := &finmind.Client{BaseURL: cfg.BaseURL, Token: os.Getenv("FINMIND_TOKEN"), HTTP: newHTTP(cfg.FinmindIntervalMS)}
	exchange := &taifex.Client{BaseURL: cfg.TaifexURL, HTTP: newHTTP(cfg.TaifexIntervalMS)}
	download := func(src source) error {
		switch src.Provider {
		case finmindProvider:
			parts, err := chunksOf(src, end)
			if err != nil {
				return err
			}
			if src.EachID != nil {
				rows, err := idRows(ctx, client, src.EachID, filepath.Dir(configPath))
				if err != nil {
					return err
				}
				ids, err := matchingIDs(rows, src.EachID.Column, src.EachID.Pattern)
				if err != nil {
					return err
				}
				parts = forEachID(parts, ids)
			}
			return ingest(ctx, archive, src, contracts, data, parts, "json", func(ctx context.Context, part chunk) ([]byte, error) {
				return client.Fetch(ctx, finmind.Query{Dataset: src.Remote, DataID: part.dataID, Start: part.first, End: part.last})
			}, finmind.Parse)
		case taifexProvider:
			report, err := taifex.ReportNamed(src.Remote)
			if err != nil {
				return err
			}
			parts, err := chunksOf(src, end)
			if err != nil {
				return err
			}
			return ingest(ctx, archive, src, contracts, data, parts, report.Extension, func(ctx context.Context, part chunk) ([]byte, error) {
				return exchange.Fetch(ctx, report, part.first, part.last)
			}, report.Parse)
		}
		return fmt.Errorf("unknown provider %q", src.Provider)
	}
	return eachProvider(cfg.Datasets, download)
}

func idRows(ctx context.Context, client *finmind.Client, list *idList, configDir string) ([]map[string]any, error) {
	if list.File == "" {
		body, err := client.Fetch(ctx, finmind.Query{Dataset: list.Remote})
		if err != nil {
			return nil, err
		}
		return finmind.Parse(body)
	}
	body, err := os.ReadFile(filepath.Join(configDir, list.File))
	if err != nil {
		return nil, err
	}
	var rows []map[string]any
	return rows, json.Unmarshal(body, &rows)
}

func eachProvider(datasets []source, download func(source) error) error {
	queues := map[string][]source{}
	for _, src := range datasets {
		queues[src.Provider] = append(queues[src.Provider], src)
	}
	failures := make(chan error, len(queues))
	for _, queue := range queues {
		go func() {
			for _, src := range queue {
				if err := download(src); err != nil {
					failures <- fmt.Errorf("%s: %w", src.Name, err)
					return
				}
			}
			failures <- nil
		}()
	}
	var failed error
	for range queues {
		failed = errors.Join(failed, <-failures)
	}
	return failed
}

type fetcher func(ctx context.Context, part chunk) ([]byte, error)

type parser func(body []byte) ([]map[string]any, error)

func ingest(ctx context.Context, archive *store.Store, src source, contracts, data string, parts []chunk, extension string, fetch fetcher, parse parser) error {
	contract, err := dataset.LoadContract(contracts, src.Contract)
	if err != nil {
		return err
	}
	var rows []map[string]any
	for _, part := range parts {
		key := fmt.Sprintf("%s/%s.%s.gz", src.Name, part.label, extension)
		partition := filepath.Join(src.Name, part.label)
		complete := archive.IsComplete(key, part.last)
		if complete && src.Partitioned && exists(bronzePath(data, partition)) {
			continue
		}
		if !complete {
			body, err := fetch(ctx, part)
			if err != nil {
				return err
			}
			parsed, err := parse(body)
			if err != nil {
				return err
			}
			if err := archive.Save(key, part.last, body, len(parsed)); err != nil {
				return err
			}
			slog.Info("fetched", "dataset", src.Name, "part", part.label, "rows", len(parsed))
		}
		body, err := archive.Load(key)
		if err != nil {
			return err
		}
		parsed, err := parse(body)
		if err != nil {
			return err
		}
		converted, err := dataset.Convert(contract, parsed)
		if err != nil {
			return err
		}
		if src.Partitioned {
			if err := writeBronze(contract, converted, data, partition); err != nil {
				return err
			}
			continue
		}
		rows = append(rows, converted...)
	}
	if src.Partitioned {
		return nil
	}
	return writeBronze(contract, rows, data, src.Name)
}

func bronzePath(data, name string) string {
	return filepath.Join(data, "bronze", name+".parquet")
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func writeBronze(contract dataset.Contract, rows []map[string]any, data, name string) error {
	encoded, err := dataset.Encode(contract, rows)
	if err != nil {
		return err
	}
	return store.WriteAtomic(bronzePath(data, name), encoded)
}
