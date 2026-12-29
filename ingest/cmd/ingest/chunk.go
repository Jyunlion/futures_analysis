package main

import (
	"errors"
	"fmt"
	"time"
)

type chunk struct {
	label string
	first string
	last  string
}

func chunksOf(src source, end time.Time) ([]chunk, error) {
	if (src.ChunkYears > 0) == (src.ChunkMonths > 0) {
		return nil, errors.New("set exactly one of chunk_years and chunk_months")
	}
	var parts []chunk
	for start := time.Date(src.StartYear, 1, 1, 0, 0, 0, 0, time.UTC); !start.After(end); start = start.AddDate(src.ChunkYears, src.ChunkMonths, 0) {
		last := start.AddDate(src.ChunkYears, src.ChunkMonths, -1)
		parts = append(parts, chunk{
			label: label(src, start, last),
			first: start.Format(time.DateOnly),
			last:  min(last.Format(time.DateOnly), end.Format(time.DateOnly)),
		})
	}
	return parts, nil
}

func label(src source, start, last time.Time) string {
	layout := "2006"
	if src.ChunkMonths > 0 {
		layout = "2006-01"
	}
	if src.ChunkYears+src.ChunkMonths == 1 {
		return start.Format(layout)
	}
	return fmt.Sprintf("%s-%s", start.Format(layout), last.Format(layout))
}
