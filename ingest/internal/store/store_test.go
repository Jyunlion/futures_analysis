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

func TestBackupManifestKeepsEntriesFromOtherMachines(t *testing.T) {
	backup := t.TempDir()
	first, second := openStore(t, backup), openStore(t, backup)
	save(t, first, "tx/2001.json.gz")
	save(t, second, "tx/2002.json.gz")
	save(t, first, "tx/2003.json.gz")
	save(t, openStore(t, backup), "tx/2004.json.gz")
	kept, err := Open(backup, "")
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"tx/2001.json.gz", "tx/2002.json.gz", "tx/2003.json.gz", "tx/2004.json.gz"} {
		if !kept.IsComplete(key, "2001-12-31") {
			t.Fatalf("backup lost %s", key)
		}
	}
	if len(second.Manifest) != 1 {
		t.Fatalf("local manifest lists files that are not local: %v", second.Manifest)
	}
}

func TestUnreadableBackupManifestStopsInsteadOfBeingReplaced(t *testing.T) {
	backup := t.TempDir()
	if err := os.WriteFile(filepath.Join(backup, "manifest.json"), []byte("{cut"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(t.TempDir(), backup); err == nil {
		t.Fatal("expected an error for a damaged backup manifest")
	}
}

func openStore(t *testing.T, backup string) *Store {
	t.Helper()
	s, err := Open(t.TempDir(), backup)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func save(t *testing.T, s *Store, key string) {
	t.Helper()
	if err := s.Save(key, "2001-12-31", []byte("payload"), 1); err != nil {
		t.Fatal(err)
	}
}
