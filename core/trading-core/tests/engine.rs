use std::collections::BTreeMap;
use trading_core::{Bar, Config, EventKind, MarketName, Report, Session, run};

fn day(date: i32, contract: u32, prices: [f64; 4]) -> Bar {
    let [open, high, low, close] = prices;
    Bar {
        date,
        session: Session::Day,
        contract,
        open,
        high,
        low,
        close,
        settlement: close,
        volume: 1000,
    }
}

fn night(date: i32, contract: u32, prices: [f64; 4]) -> Bar {
    Bar {
        session: Session::Night,
        settlement: 0.0,
        ..day(date, contract, prices)
    }
}

fn free() -> Config {
    Config {
        commission_per_lot: Some(vec![0.0; 3]),
        slippage_points: Some(0.0),
        slippage_rate: Some(0.0),
        cost_multiplier: 0.0,
        max_daily_loss: 1.0,
        max_trade_loss: 1.0,
        ..Config::default()
    }
}

fn targets(entries: &[(i32, f64)]) -> BTreeMap<i32, f64> {
    entries.iter().copied().collect()
}

fn kinds(report: &Report) -> Vec<EventKind> {
    report.events.iter().map(|e| e.kind).collect()
}

fn flat(price: f64) -> [f64; 4] {
    [price; 4]
}

#[test]
fn decision_fills_at_next_day_open_not_same_day() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, [10100.0, 10300.0, 10100.0, 10200.0]),
    ];
    let report = run(&bars, &targets(&[(20240102, 1.0)]), &free()).unwrap();
    assert_eq!(report.daily[0].units, 0);
    assert_eq!(report.daily[1].units, 9);
    assert_eq!(report.daily[1].equity, 1_000_000.0 + 9.0 * 10.0 * 100.0);
}

#[test]
fn night_session_does_not_fill_but_is_monitored() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        night(20240104, 202402, [9900.0, 9900.0, 8000.0, 9900.0]),
        day(20240104, 202402, flat(9900.0)),
    ];
    let report = run(&bars, &targets(&[(20240102, 4.0), (20240103, 4.0)]), &free()).unwrap();
    let halt = report.events.iter().find(|e| e.kind == EventKind::DrawdownHalt).unwrap();
    assert_eq!((halt.date, halt.price), (20240104, 9125.0));
    assert_eq!(report.daily[2].equity, 650_000.0);
}

#[test]
fn gap_through_the_stop_fills_at_the_open() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        day(20240104, 202402, [8500.0, 8600.0, 8400.0, 8600.0]),
        day(20240105, 202402, flat(8600.0)),
    ];
    let all = targets(&[(20240102, 4.0), (20240103, 4.0), (20240104, 4.0)]);
    let report = run(&bars, &all, &free()).unwrap();
    assert_eq!(report.daily[2].equity, 400_000.0);
    assert_eq!(report.daily[3].units, 0);
}

#[test]
fn locked_limit_delays_exit_to_next_session() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        day(20240104, 202402, flat(9000.0)),
        day(20240105, 202402, [8200.0, 8300.0, 8100.0, 8200.0]),
    ];
    let config = Config {
        max_daily_loss: 0.2,
        ..free()
    };
    let report = run(&bars, &targets(&[(20240102, 3.0), (20240103, 3.0), (20240104, 3.0)]), &config).unwrap();
    assert_eq!(
        kinds(&report),
        [EventKind::Trade, EventKind::Unfilled, EventKind::DailyLossStop]
    );
    assert_eq!(report.daily[3].equity, 1_000_000.0 - 300.0 * 1800.0);
}

#[test]
fn roll_uses_real_prices_of_both_contracts() {
    let bars = [
        day(20240111, 202401, flat(10000.0)),
        day(20240111, 202402, flat(9900.0)),
        day(20240112, 202401, flat(10000.0)),
        day(20240112, 202402, flat(9900.0)),
        day(20240115, 202401, flat(10000.0)),
        day(20240115, 202402, flat(9900.0)),
    ];
    let report = run(&bars, &targets(&[(20240111, 1.0), (20240112, 1.0)]), &free()).unwrap();
    assert_eq!(kinds(&report), [EventKind::Trade, EventKind::Roll, EventKind::Roll]);
    assert_eq!(report.daily[2].contract, 202402);
    assert_eq!(report.daily[2].equity, 1_000_000.0);
}

#[test]
fn charges_commission_tax_and_slippage() {
    let bars = [day(20240102, 202402, flat(20000.0)), day(20240103, 202402, flat(20000.0))];
    let config = Config {
        initial_capital: 4_000_000.0,
        ..Config::default()
    };
    let report = run(&bars, &targets(&[(20240102, 1.0)]), &config).unwrap();
    assert_eq!(report.daily[1].units, 20);
    assert_eq!(report.daily[1].cost, 50.0 + 80.0 + 2.0 * 200.0);
}

#[test]
fn adding_one_micro_contract_pays_for_one_contract_only() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        day(20240104, 202402, flat(10000.0)),
    ];
    let config = Config {
        initial_capital: 2_000_000.0,
        commission_per_lot: Some(vec![50.0, 25.0, 15.0]),
        cost_multiplier: 1.0,
        rebalance_band: 0.0,
        allow_adding_to_losers: true,
        ..free()
    };
    let plan = targets(&[(20240102, 0.95), (20240103, 1.001)]);
    let report = run(&bars, &plan, &config).unwrap();
    assert_eq!([report.daily[1].units, report.daily[2].units], [19, 20]);
    assert_eq!(report.daily[2].cost, 15.0 + 2.0);
}

#[test]
fn trade_loss_stop_adds_up_over_several_days() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        day(20240104, 202402, [9500.0, 9600.0, 9400.0, 9500.0]),
        day(20240105, 202402, [9400.0, 9400.0, 8700.0, 9000.0]),
    ];
    let config = Config {
        max_trade_loss: 0.25,
        ..free()
    };
    let report = run(&bars, &targets(&[(20240102, 2.0)]), &config).unwrap();
    assert_eq!(kinds(&report), [EventKind::Trade, EventKind::TradeLossStop]);
    assert_eq!((report.events[1].date, report.events[1].price), (20240105, 8750.0));
    assert_eq!(report.daily[3].equity, 750_000.0);
}

#[test]
fn broker_liquidates_below_a_quarter_of_the_initial_margin() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        day(20240104, 202402, [9500.0, 9500.0, 8300.0, 8400.0]),
    ];
    let config = Config {
        max_drawdown: 0.99,
        ..free()
    };
    let report = run(&bars, &targets(&[(20240102, 5.0)]), &config).unwrap();
    assert_eq!(kinds(&report), [EventKind::Trade, EventKind::BrokerLiquidation]);
    assert_eq!(report.daily[2].equity, 50.0 * 265_000.0 / 20.0 * 0.25);
}

#[test]
fn never_adds_to_a_losing_trade() {
    let bars = [
        day(20240102, 202402, flat(10000.0)),
        day(20240103, 202402, flat(10000.0)),
        day(20240104, 202402, flat(9800.0)),
        day(20240105, 202402, flat(9800.0)),
    ];
    let plan = targets(&[(20240102, 1.0), (20240103, 1.0), (20240104, 3.0)]);
    let strict = run(&bars, &plan, &free()).unwrap();
    assert_eq!(strict.daily[3].units, 10);
    let loose = run(
        &bars,
        &plan,
        &Config {
            allow_adding_to_losers: true,
            ..free()
        },
    )
    .unwrap();
    assert!(loose.daily[3].units > 10);
}

#[test]
fn margin_call_shrinks_the_position_at_next_open() {
    let bars = [
        day(20100601, 201007, flat(7000.0)),
        day(20100602, 201007, flat(7000.0)),
        day(20100603, 201007, [7000.0, 7000.0, 6900.0, 6900.0]),
        day(20100604, 201007, flat(6900.0)),
    ];
    let config = Config {
        max_leverage: 20.0,
        max_margin_usage: 1.0,
        max_drawdown: 0.99,
        ..free()
    };
    let report = run(
        &bars,
        &targets(&[(20100601, 18.0), (20100602, 18.0), (20100603, 18.0)]),
        &config,
    )
    .unwrap();
    assert!(kinds(&report).contains(&EventKind::MarginCall));
    assert!(report.daily[3].units < report.daily[2].units && report.daily[3].units > 0);
}

#[test]
fn stopped_direction_stays_out_until_signal_changes() {
    let bars: Vec<Bar> = [10000.0, 10000.0, 9000.0, 9000.0, 9000.0, 9000.0]
        .iter()
        .enumerate()
        .map(|(i, &p)| day(20240102 + i as i32, 202402, [p, p + 10.0, p - 10.0, p]))
        .collect();
    let config = Config {
        max_trade_loss: 0.1,
        ..free()
    };
    let plan = targets(&[
        (20240102, 2.0),
        (20240103, 2.0),
        (20240104, 2.0),
        (20240105, -1.0),
        (20240106, 1.0),
    ]);
    let report = run(&bars, &plan, &config).unwrap();
    let units: Vec<i64> = report.daily.iter().map(|d| d.units.signum()).collect();
    assert_eq!(units, [0, 1, 0, 0, -1, 1]);
}

#[test]
fn stopped_direction_reopens_after_the_cooldown() {
    let bars: Vec<Bar> = [10000.0, 10000.0, 9000.0, 9000.0, 9000.0, 9000.0, 9000.0]
        .iter()
        .enumerate()
        .map(|(i, &p)| day(20240102 + i as i32, 202402, [p, p + 10.0, p - 10.0, p]))
        .collect();
    let config = Config {
        max_trade_loss: 0.1,
        reentry_cooldown_days: 2,
        ..free()
    };
    let plan: BTreeMap<i32, f64> = bars.iter().map(|b| (b.date, 2.0)).collect();
    let report = run(&bars, &plan, &config).unwrap();
    let units: Vec<i64> = report.daily.iter().map(|d| d.units.signum()).collect();
    assert_eq!(units, [0, 1, 0, 0, 0, 1, 1]);
}

#[test]
fn rejects_bad_input() {
    let bar = day(20240102, 202402, flat(10000.0));
    assert!(run(&[bar, bar], &BTreeMap::new(), &free()).is_err());
    assert!(run(&[day(20240102, 202402, [f64::NAN; 4])], &BTreeMap::new(), &free()).is_err());
    assert!(run(&[bar], &targets(&[(20240102, f64::NAN)]), &free()).is_err());
}

#[test]
fn gold_rolls_mid_month_and_pays_gold_costs() {
    let bars = [
        day(20080414, 200804, flat(3000.0)),
        day(20080414, 200806, flat(3010.0)),
        day(20080415, 200804, flat(3000.0)),
        day(20080415, 200806, flat(3010.0)),
    ];
    let config = Config {
        market: MarketName::Gold,
        ..Config::default()
    };
    let start = [day(20080411, 200804, flat(3000.0)), day(20080411, 200806, flat(3010.0))];
    let all: Vec<Bar> = start.into_iter().chain(bars).collect();
    let report = run(&all, &targets(&[(20080411, 1.0), (20080414, 1.0)]), &config).unwrap();
    assert_eq!(report.daily[1].units, 33);
    assert_eq!(report.daily[1].cost, 3.0 * (50.0 + 1.0 + 150.0) + 3.0 * (15.0 + 0.0 + 15.0));
    assert_eq!(report.daily[2].contract, 200806);
}

#[test]
fn rejects_commissions_that_do_not_match_the_contract_sizes() {
    let config = Config {
        market: MarketName::Gold,
        ..free()
    };
    assert!(run(&[], &targets(&[]), &config).is_err());
}
