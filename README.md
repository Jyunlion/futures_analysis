# 台指期波段交易研究

用台灣指數期貨（大台、小台、微台）研究持有數天到數週的交易策略。流程是回測過關、模擬交易、經擁有者同意後才用真錢。

目前進度與結論看 [`docs/status.md`](docs/status.md)，其他文件看 [`docs/README.md`](docs/README.md)。

## 執行

需要 Go 1.27、Rust 1.100、Python 3.13 與 uv。

```bash
cd ingest && go run ./cmd/ingest          # 下載資料，中斷後重跑會接續
cd ../research && uv sync                 # 安裝套件並編譯交易核心
uv run python -m futures_research.baselines   # 跑基準策略
```

FinMind token 放在環境變數 `FINMIND_TOKEN`，不可寫進檔案。`-backup <目錄>` 會另存一份原始資料。

## 測試

```bash
cd ingest && go test ./...
cd core && cargo test
cd research && uv run pytest -q
```
