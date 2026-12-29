package store

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"time"
)

type Entry struct {
	SHA256    string    `json:"sha256"`
	Rows      int       `json:"rows"`
	Through   string    `json:"through"`
	FetchedAt time.Time `json:"fetched_at"`
}

type Store struct {
	Root      string
	BackupDir string
	Manifest  map[string]Entry
	mu        sync.Mutex
}

func Open(root, backupDir string) (*Store, error) {
	s := &Store{Root: root, BackupDir: backupDir, Manifest: map[string]Entry{}}
	raw, err := os.ReadFile(s.manifestPath())
	if errors.Is(err, fs.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return nil, err
	}
	return s, json.Unmarshal(raw, &s.Manifest)
}

func (s *Store) manifestPath() string { return filepath.Join(s.Root, "manifest.json") }

func (s *Store) IsComplete(key, through string) bool {
	s.mu.Lock()
	entry, ok := s.Manifest[key]
	s.mu.Unlock()
	if !ok || entry.Through < through {
		return false
	}
	body, err := os.ReadFile(filepath.Join(s.Root, key))
	return err == nil && digest(body) == entry.SHA256
}

func (s *Store) Save(key, through string, body []byte, rows int) error {
	var packed bytes.Buffer
	zw := gzip.NewWriter(&packed)
	if _, err := zw.Write(body); err != nil {
		return err
	}
	if err := zw.Close(); err != nil {
		return err
	}
	if err := WriteAtomic(filepath.Join(s.Root, key), packed.Bytes()); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Manifest[key] = Entry{SHA256: digest(packed.Bytes()), Rows: rows, Through: through, FetchedAt: time.Now().UTC().Truncate(time.Second)}
	manifest, err := json.MarshalIndent(s.Manifest, "", "  ")
	if err != nil {
		return err
	}
	if err := WriteAtomic(s.manifestPath(), manifest); err != nil {
		return err
	}
	if s.BackupDir == "" {
		return nil
	}
	if err := WriteAtomic(filepath.Join(s.BackupDir, key), packed.Bytes()); err != nil {
		return fmt.Errorf("backup: %w", err)
	}
	return WriteAtomic(filepath.Join(s.BackupDir, "manifest.json"), manifest)
}

func (s *Store) Load(key string) ([]byte, error) {
	file, err := os.Open(filepath.Join(s.Root, key))
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()
	zr, err := gzip.NewReader(file)
	if err != nil {
		return nil, err
	}
	return io.ReadAll(zr)
}

func WriteAtomic(path string, body []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	temporary := path + ".partial"
	if err := os.WriteFile(temporary, body, 0o644); err != nil {
		return err
	}
	return os.Rename(temporary, path)
}

func digest(body []byte) string {
	sum := sha256.Sum256(body)
	return hex.EncodeToString(sum[:])
}
