# 架構

## 概觀
```mermaid
flowchart LR
  F[FinMind API] --> G[ingest：Go 下載]
  G --> R[(data/raw：原始備份)]
  G --> B[(data/bronze：Parquet)]
  B --> P[research：Python 整理、訊號、分析]
  P -->|每日目標槓桿| C[core：Rust 交易核心]
  C -->|權益與成交| P
```

## 資料夾與依賴
| 位置 | 職責 | 不可以 |
|---|---|---|
| `ingest/` | 限流、續傳、備份、轉 Parquet | 放交易規則或特徵 |
| `contracts/` | Go 與 Python 共用的欄位約定 | |
| `core/trading-core` | 期貨口數、現股股數、成本、保證金、換月、停損 | 依賴 Python 或讀檔 |
| `core/trading-core-py` | PyO3 介面，只轉換型別 | 放規則 |
| `research/` | 檢查資料、訊號、統計 | 重寫交易規則 |

策略只輸出「日期 D 的目標槓桿」，現股則是「日期 D 的股票名單」。交易核心負責延到下一日成交，策略端無法改變成交時點。

## 設定、錯誤與測試
- 金鑰只從環境變數讀。欄位不符、重複鍵、價格不合理都直接中止，不靜默略過。
- Go 測試在各套件旁，Rust 整合測試在 `tests/`，Python 在 `research/tests/`。

## 參考資料
[Go 模組結構](https://go.dev/doc/modules/layout)、[Cargo 套件結構](https://doc.rust-lang.org/cargo/guide/project-layout.html)、[maturin](https://www.maturin.rs/)。本次依既有知識採用，未逐頁查證。

## 決策紀錄
| 日期 | 決策 | 其他選項 | 理由 |
|---|---|---|---|
| 2026-12-29 | Rust 以 PyO3 直接嵌入 Python | CLI 加檔案（範本預設） | 擁有者指定；一次回測只要毫秒，可大量重跑 |
| 2026-12-29 | 不用資料庫，只用 Parquet | PostgreSQL、SQLite | 單機批次研究，沒有並行寫入 |
| 2026-12-29 | 不建部署流程 | 測試站 | 目前沒有服務可部署 |
