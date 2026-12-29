package main

import (
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"time"
)

type chunk struct {
	dataID string
	label  string
	first  string
	last   string
}

func chunksOf(src source, end time.Time) ([]chunk, error) {
	if (src.ChunkYears > 0) == (src.ChunkMonths > 0) {
		return nil, errors.New("set exactly one of chunk_years and chunk_months")
	}
	var parts []chunk
	for start := time.Date(src.StartYear, 1, 1, 0, 0, 0, 0, time.UTC); !start.After(end); start = start.AddDate(src.ChunkYears, src.ChunkMonths, 0) {
		last := start.AddDate(src.ChunkYears, src.ChunkMonths, -1)
		parts = append(parts, chunk{
			dataID: src.DataID,
			label:  label(src, start, last),
			first:  start.Format(time.DateOnly),
			last:   min(last.Format(time.DateOnly), end.Format(time.DateOnly)),
		})
	}
	return parts, nil
}

func forEachID(parts []chunk, ids []string) []chunk {
	expanded := make([]chunk, 0, len(parts)*len(ids))
	for _, id := range ids {
		for _, part := range parts {
			part.dataID = id
			part.label = id + "/" + part.label
			expanded = append(expanded, part)
		}
	}
	return expanded
}

func matchingIDs(rows []map[string]any, column, pattern string) ([]string, error) {
	expression, err := regexp.Compile(pattern)
	if err != nil {
		return nil, err
	}
	found := map[string]bool{}
	for _, row := range rows {
		if id, ok := row[column].(string); ok && expression.MatchString(id) {
			found[id] = true
		}
	}
	if len(found) == 0 {
		return nil, fmt.Errorf("no value of %s matches %s", column, pattern)
	}
	return slices.Sorted(maps.Keys(found)), nil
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
