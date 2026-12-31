use std::collections::BTreeMap;
use trading_core::stocks::target_weights;
use trading_core::{StockBar, StockConfig, StockEventKind, StockReport, run_stocks};

const FIRST: i32 = 20100104;

fn bar(day: i32, stock: u32, open: f64, close: f64) -> StockBar {
    StockBar {
        date: FIRST + day,
        stock,
        open,
        close,
        volume: 1_000,
        cash_dividend: 0.0,
        share_ratio: 1.0,
    }
}

fn free() -> StockConfig {
    StockConfig {
        commission_rate: 0.0,
        min_commission: 0.0,
        cost_multiplier: 0.0,
        max_drawdown: 1.0,
        ..StockConfig::default()
    }
}

fn run(bars: &[StockBar], baskets: &[(i32, &[u32])], config: &StockConfig) -> StockReport {
    let plan: BTreeMap<i32, Vec<u32>> = baskets.iter().map(|&(day, stocks)| (FIRST + day, stocks.to_vec())).collect();
    run_stocks(bars, &plan, config).unwrap()
}

fn filled(report: &StockReport, kind: StockEventKind) -> Vec<(i32, u32, i64)> {
    report
        .events
        .iter()
        .filter(|e| e.kind == kind)
        .map(|e| (e.date - FIRST, e.stock, e.shares))
        .collect()
}

#[test]
fn buys_whole_shares_at_the_next_open_sized_on_the_previous_close() {
    let bars = [bar(0, 1, 30.0, 30.0), bar(1, 1, 31.0, 32.0)];
    let report = run(&bars, &[(0, &[1])], &free());
    let count = 26_666;
    assert_eq!(filled(&report, StockEventKind::Buy), vec![(1, 1, count)]);
    assert!((report.daily[1].equity - (1_000_000.0 + count as f64)).abs() < 1e-6);
}

#[test]
fn small_orders_pay_the_minimum_commission_and_sales_pay_tax() {
    let config = StockConfig {
        initial_capital: 10_000.0,
        ..StockConfig::default()
    };
    let bars = [bar(0, 1, 40.0, 40.0), bar(1, 1, 40.0, 40.0), bar(2, 1, 40.0, 40.0)];
    let report = run(&bars, &[(0, &[1]), (1, &[])], &config);
    let amount = 200.0 * 40.0;
    let slippage = amount * 0.05 / 40.0;
    assert!((report.events[0].cost - (20.0 + slippage)).abs() < 1e-9);
    assert!((report.events[1].cost - (20.0 + slippage + amount * 0.003)).abs() < 1e-9);
}

#[test]
fn a_locked_limit_delays_the_order_to_the_next_day() {
    let bars = [
        bar(0, 1, 100.0, 100.0),
        bar(1, 1, 107.0, 107.0),
        bar(2, 1, 108.0, 108.0),
        bar(3, 1, 100.5, 100.5),
        bar(4, 1, 101.0, 101.0),
    ];
    let report = run(&bars, &[(0, &[1]), (2, &[])], &free());
    assert_eq!(filled(&report, StockEventKind::Unfilled), vec![(1, 1, 8_000), (3, 1, -8_000)]);
    assert_eq!(filled(&report, StockEventKind::Buy), vec![(2, 1, 8_000)]);
    assert_eq!(filled(&report, StockEventKind::Sell), vec![(4, 1, -8_000)]);
}

#[test]
fn dividends_arrive_as_cash_after_tax_and_unknown_share_changes_keep_the_value() {
    let mut bars = vec![
        bar(0, 1, 100.0, 100.0),
        bar(1, 1, 100.0, 100.0),
        bar(2, 1, 90.0, 90.0),
        bar(3, 1, 180.0, 180.0),
    ];
    bars[2].cash_dividend = 10.0;
    bars[3].share_ratio = 0.5;
    let kept = run(&bars, &[(0, &[1])], &free());
    assert!(kept.daily.iter().all(|d| (d.equity - 1_000_000.0).abs() < 1e-6));
    let taxed = run(
        &bars,
        &[(0, &[1])],
        &StockConfig {
            dividend_tax_rate: 0.28,
            ..free()
        },
    );
    assert!((taxed.daily[3].equity - (1_000_000.0 - 8_000.0 * 2.8)).abs() < 1e-6);
}

#[test]
fn a_waiting_purchase_follows_a_share_change() {
    let mut bars = vec![bar(0, 1, 100.0, 100.0), bar(1, 1, 107.0, 107.0), bar(2, 1, 53.5, 53.5)];
    bars[2].share_ratio = 2.0;
    let report = run(&bars, &[(0, &[1])], &free());
    assert_eq!(filled(&report, StockEventKind::Buy), vec![(2, 1, 16_000)]);
}

#[test]
fn delisted_stock_is_settled_at_its_last_close() {
    let bars = [
        bar(0, 1, 50.0, 50.0),
        bar(0, 2, 50.0, 50.0),
        bar(1, 1, 50.0, 40.0),
        bar(1, 2, 50.0, 50.0),
        bar(2, 2, 50.0, 50.0),
    ];
    let report = run(&bars, &[(0, &[1, 2]), (1, &[2])], &free());
    assert_eq!(filled(&report, StockEventKind::Delisted), vec![(2, 1, -8_000)]);
    assert!((report.daily[2].equity - 920_000.0).abs() < 1e-6);
}

#[test]
fn drawdown_halt_sells_everything_and_ignores_later_baskets() {
    let config = StockConfig {
        max_drawdown: 0.05,
        ..free()
    };
    let bars: Vec<StockBar> = [100.0, 100.0, 93.5, 93.0, 93.0, 93.0]
        .iter()
        .enumerate()
        .map(|(day, &price)| bar(day as i32, 1, price, price))
        .collect();
    let report = run(&bars, &[(0, &[1]), (3, &[1])], &config);
    assert_eq!(filled(&report, StockEventKind::DrawdownHalt).len(), 1);
    assert_eq!(filled(&report, StockEventKind::Sell), vec![(3, 1, -8_000)]);
    assert_eq!(report.daily[5].holdings, 0);
}

#[test]
fn purchases_never_overdraw_cash() {
    let config = StockConfig {
        exposure: 1.0,
        ..StockConfig::default()
    };
    let bars = [bar(0, 1, 100.0, 100.0), bar(1, 1, 106.0, 106.0)];
    let report = run(&bars, &[(0, &[1])], &config);
    let day = &report.daily[1];
    assert!(day.equity - day.invested >= 0.0 && day.invested > 980_000.0);
}

#[test]
fn weights_fund_new_stocks_and_trim_only_large_positions() {
    let config = StockConfig::default();
    let (weights, target) = target_weights(&BTreeMap::from([(1, 0.5), (2, 0.1), (3, 0.1)]), 1, &config);
    assert!((target - 0.2).abs() < 1e-12);
    assert!((weights[&1] / weights[&2] - 4.0).abs() < 1e-9);
    assert!((weights.values().sum::<f64>() + target - 0.8).abs() < 1e-12);
    let (untouched, _) = target_weights(&BTreeMap::from([(1, 0.1)]), 1, &config);
    assert_eq!(untouched[&1], 0.1);
}

#[test]
fn bad_input_is_rejected() {
    let bars = [bar(0, 1, 100.0, 100.0), bar(0, 1, 100.0, 100.0)];
    assert!(run_stocks(&bars, &BTreeMap::new(), &free()).is_err());
    assert!(run_stocks(&bars[..1], &BTreeMap::from([(FIRST, vec![9])]), &free()).is_err());
}
