package store

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSavedChunkSurvivesReopenAndDetectsCorruption(t *testing.T) {
	root, backup := t.TempDir(), t.TempDir()
	s, err := Open(root, backup)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Save("tx/2001.json.gz", "2001-12-31", []byte("payload"), 1); err != nil {
		t.Fatal(err)
	}
	reopened, err := Open(root, backup)
	if err != nil {
		t.Fatal(err)
	}
	if !reopened.IsComplete("tx/2001.json.gz", "2001-12-31") {
		t.Fatal("saved chunk must be skipped on resume")
	}
	if reopened.IsComplete("tx/2001.json.gz", "2002-01-05") {
		t.Fatal("chunk that ends earlier than requested must be fetched again")
	}
	if body, err := reopened.Load("tx/2001.json.gz"); err != nil || string(body) != "payload" {
		t.Fatalf("body=%q err=%v", body, err)
	}
	if _, err := os.Stat(filepath.Join(backup, "tx/2001.json.gz")); err != nil {
		t.Fatal("backup is missing")
	}
	if err := os.WriteFile(filepath.Join(root, "tx/2001.json.gz"), []byte("cut"), 0o644); err != nil {
		t.Fatal(err)
	}
	if reopened.IsComplete("tx/2001.json.gz", "2001-12-31") {
		t.Fatal("corrupted chunk must be fetched again")
	}
}
