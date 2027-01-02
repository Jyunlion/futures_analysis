use crate::calendar::roll_date;
use crate::market::{Bar, TradingDate, group_by_date};
use crate::rules::{AssumedCosts, Margin, MarketName, MarketRules, official};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub initial_capital: f64,
    pub market: MarketName,
    pub commission_per_lot: Option<Vec<f64>>,
    pub slippage_points: Option<f64>,
    pub slippage_rate: Option<f64>,
    pub cost_multiplier: f64,
    pub roll_days_before_expiry: i32,
    pub current_products: bool,
    pub max_leverage: f64,
    pub max_margin_usage: f64,
    pub rebalance_band: f64,
    pub allow_adding_to_losers: bool,
    pub max_drawdown: f64,
    pub max_daily_loss: f64,
    pub max_trade_loss: f64,
    pub broker_liquidation_ratio: f64,
    pub reentry_cooldown_days: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            initial_capital: 1_000_000.0,
            market: MarketName::default(),
            commission_per_lot: None,
            slippage_points: None,
            slippage_rate: None,
            cost_multiplier: 1.0,
            roll_days_before_expiry: 2,
            current_products: true,
            max_leverage: 10.0,
            max_margin_usage: 0.8,
            rebalance_band: 0.1,
            allow_adding_to_losers: false,
            max_drawdown: 0.35,
            max_daily_loss: 0.2,
            max_trade_loss: 0.25,
            broker_liquidation_ratio: 0.25,
            reentry_cooldown_days: 20,
        }
    }
}

impl Config {
    fn costs(&self) -> AssumedCosts {
        let assumed = official(self.market).assumed_costs.clone();
        AssumedCosts {
            commission_per_lot: self.commission_per_lot.clone().unwrap_or(assumed.commission_per_lot),
            slippage_points: self.slippage_points.unwrap_or(assumed.slippage_points),
            slippage_rate: self.slippage_rate.unwrap_or(assumed.slippage_rate),
        }
    }

    fn validate(&self) -> Result<(), String> {
        let fraction = |v: f64| v > 0.0 && v <= 1.0;
        let costs = self.costs();
        if !(self.initial_capital > 0.0 && self.cost_multiplier >= 0.0 && costs.slippage_points >= 0.0) {
            return Err("capital must be positive and costs must not be negative".into());
        }
        if costs.commission_per_lot.len() != official(self.market).products.len() {
            return Err("commission_per_lot needs one value for each contract size".into());
        }
        if ![
            self.max_drawdown,
            self.max_daily_loss,
            self.max_trade_loss,
            self.max_margin_usage,
        ]
        .into_iter()
        .all(fraction)
        {
            return Err("risk limits must be within (0, 1]".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Trade,
    Roll,
    Expired,
    MarginCall,
    BrokerLiquidation,
    DailyLossStop,
    TradeLossStop,
    DrawdownHalt,
    Unfilled,
}

impl EventKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Trade => "trade",
            Self::Roll => "roll",
            Self::Expired => "expired",
            Self::MarginCall => "margin_call",
            Self::BrokerLiquidation => "broker_liquidation",
            Self::DailyLossStop => "daily_loss_stop",
            Self::TradeLossStop => "trade_loss_stop",
            Self::DrawdownHalt => "drawdown_halt",
            Self::Unfilled => "unfilled",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Event {
    pub date: i32,
    pub kind: EventKind,
    pub contract: u32,
    pub units: i64,
    pub price: f64,
    pub cost: f64,
}

#[derive(Clone, Debug)]
pub struct DailyRecord {
    pub date: i32,
    pub equity: f64,
    pub units: i64,
    pub contract: u32,
    pub settlement: f64,
    pub cost: f64,
}

#[derive(Debug, Default)]
pub struct Report {
    pub daily: Vec<DailyRecord>,
    pub events: Vec<Event>,
}

struct Account<'a> {
    config: &'a Config,
    rules: &'a MarketRules,
    costs: AssumedCosts,
    equity: f64,
    peak: f64,
    day_start: f64,
    trade_start: f64,
    units: i64,
    lots: Vec<i64>,
    contract: u32,
    mark: f64,
    cost_today: f64,
    halted: bool,
    exit_pending: Option<EventKind>,
    margin_call: bool,
    blocked_direction: i64,
    days_since_stop: u32,
    events: Vec<Event>,
}

pub fn run(bars: &[Bar], targets: &BTreeMap<i32, f64>, config: &Config) -> Result<Report, String> {
    config.validate()?;
    if targets.values().any(|t| !t.is_finite()) {
        return Err("targets must be finite".into());
    }
    let dates = group_by_date(bars)?;
    let mut account = Account::new(config, official(config.market));
    let mut report = Report::default();
    let mut decision: Option<f64> = None;
    let mut previous_marks: BTreeMap<u32, f64> = BTreeMap::new();
    for (&date, trading) in &dates {
        account.start_date();
        if let Some(bar) = trading.night.get(&account.contract) {
            account.run_session(date, bar, &previous_marks);
        }
        let session_done = account.open_day(date, trading, decision, &previous_marks);
        if let Some(bar) = trading.day.get(&account.contract).filter(|_| !session_done) {
            account.run_session(date, bar, &previous_marks);
        }
        account.settle(date, trading);
        report.daily.push(DailyRecord {
            date,
            equity: account.equity,
            units: account.units,
            contract: account.contract,
            settlement: account.mark,
            cost: account.cost_today,
        });
        previous_marks.extend(
            trading
                .day
                .iter()
                .filter(|(_, b)| b.mark() > 0.0)
                .map(|(&c, b)| (c, b.mark())),
        );
        decision = targets.get(&date).copied();
    }
    report.events = account.events;
    Ok(report)
}

impl<'a> Account<'a> {
    fn new(config: &'a Config, rules: &'a MarketRules) -> Self {
        let equity = config.initial_capital;
        Self {
            config,
            rules,
            costs: config.costs(),
            equity,
            peak: equity,
            day_start: equity,
            trade_start: equity,
            units: 0,
            lots: rules.no_lots(),
            contract: 0,
            mark: 0.0,
            cost_today: 0.0,
            halted: false,
            exit_pending: None,
            margin_call: false,
            blocked_direction: 0,
            days_since_stop: 0,
            events: Vec::new(),
        }
    }

    fn start_date(&mut self) {
        self.day_start = self.equity;
        self.days_since_stop = self.days_since_stop.saturating_add(1);
        if self.days_since_stop > self.config.reentry_cooldown_days {
            self.blocked_direction = 0;
        }
        self.cost_today = 0.0;
    }

    fn move_mark(&mut self, price: f64) {
        self.equity += self.units as f64 * self.rules.unit_value() * (price - self.mark);
        self.mark = price;
    }

    fn record(&mut self, date: i32, kind: EventKind, contract: u32, units: i64, price: f64, cost: f64) {
        self.events.push(Event {
            date,
            kind,
            contract,
            units,
            price,
            cost,
        });
    }

    fn trading_cost(&self, date: i32, after: &[i64], price: f64) -> f64 {
        let slippage = self.costs.slippage_points.max(price * self.costs.slippage_rate);
        let mut total = 0.0;
        for (i, commission) in self.costs.commission_per_lot.iter().enumerate() {
            let count = (after[i] - self.lots[i]).abs() as f64;
            let multiplier = self.rules.products[i].multiplier as f64;
            let tax = (price * multiplier * self.rules.tax_rate(date)).round();
            total += count * (commission + tax + slippage * multiplier);
        }
        total * self.config.cost_multiplier
    }

    fn execute(&mut self, date: i32, units: i64, contract: u32, price: f64, kind: EventKind) {
        self.mark = price;
        let lots = self.rules.adjusted_lots(&self.lots, units);
        let cost = self.trading_cost(date, &lots, price);
        let opens_trade = self.units == 0 || self.units.signum() != units.signum();
        if opens_trade && kind != EventKind::Roll {
            self.trade_start = self.equity;
        }
        self.equity -= cost;
        self.cost_today += cost;
        self.record(date, kind, contract, units - self.units, price, cost);
        self.units = units;
        self.lots = lots;
        self.contract = contract;
    }

    fn blocked(&self, date: i32, bar: &Bar, buying: bool, previous: &BTreeMap<u32, f64>) -> bool {
        let reference = previous.get(&bar.contract).copied().unwrap_or(bar.open);
        bar.blocks_order(buying, reference, self.rules.price_limit(date))
    }

    fn stop_floor(&self, date: i32) -> (f64, EventKind) {
        let margin = self.rules.margin(date, self.mark);
        let required = margin.initial_per_unit * self.units.abs() as f64;
        [
            (self.peak * (1.0 - self.config.max_drawdown), EventKind::DrawdownHalt),
            (required * self.config.broker_liquidation_ratio, EventKind::BrokerLiquidation),
            (self.day_start * (1.0 - self.config.max_daily_loss), EventKind::DailyLossStop),
            (
                self.trade_start * (1.0 - self.config.max_trade_loss),
                EventKind::TradeLossStop,
            ),
        ]
        .into_iter()
        .fold(
            (f64::MIN, EventKind::DrawdownHalt),
            |best, next| if next.0 > best.0 { next } else { best },
        )
    }

    fn run_session(&mut self, date: i32, bar: &Bar, previous: &BTreeMap<u32, f64>) {
        if self.units == 0 || !bar.traded() {
            return;
        }
        let long = self.units > 0;
        let per_point = self.units as f64 * self.rules.unit_value();
        let equity_at = |price: f64| self.equity + per_point * (price - self.mark);
        let (floor, kind) = self.stop_floor(date);
        let worst = if long { bar.low } else { bar.high };
        if self.exit_pending.is_none() && equity_at(worst) > floor {
            return;
        }
        let trigger = self.mark + (floor - self.equity) / per_point;
        let opened_through = self.exit_pending.is_some() || equity_at(bar.open) <= floor;
        let kind = self.exit_pending.unwrap_or(kind);
        if self.blocked(date, bar, !long, previous) {
            self.exit_pending = Some(kind);
            self.record(date, EventKind::Unfilled, bar.contract, -self.units, bar.open, 0.0);
            return;
        }
        let price = if opened_through { bar.open } else { trigger };
        self.liquidate(date, price, kind);
    }

    fn liquidate(&mut self, date: i32, price: f64, kind: EventKind) {
        let direction = self.units.signum();
        self.move_mark(price);
        self.execute(date, 0, self.contract, price, kind);
        self.exit_pending = None;
        self.blocked_direction = direction;
        self.days_since_stop = 0;
        self.halted |= kind == EventKind::DrawdownHalt || self.equity <= self.peak * (1.0 - self.config.max_drawdown);
    }

    fn open_day(&mut self, date: i32, trading: &TradingDate, decision: Option<f64>, previous: &BTreeMap<u32, f64>) -> bool {
        if self.halted && self.units == 0 {
            return false;
        }
        if self.units != 0 {
            match trading.day.get(&self.contract) {
                Some(bar) if bar.traded() => {
                    let through = self.equity + self.units as f64 * self.rules.unit_value() * (bar.open - self.mark)
                        <= self.stop_floor(date).0;
                    if through || self.exit_pending.is_some() {
                        self.run_session(date, bar, previous);
                        return true;
                    }
                }
                Some(_) => return false,
                None => {
                    self.record(date, EventKind::Expired, self.contract, -self.units, self.mark, 0.0);
                    self.units = 0;
                    self.lots = self.rules.no_lots();
                }
            }
        }
        let Some(target) = decision.or((self.units != 0).then_some(f64::NAN)) else {
            return false;
        };
        let Some(contract) = self.choose_contract(date, trading) else {
            return false;
        };
        let bar = trading.day[&contract];
        let desired = self.desired_units(date, target, &bar, trading);
        self.rebalance(date, trading, contract, desired, previous);
        false
    }

    fn choose_contract(&self, date: i32, trading: &TradingDate) -> Option<u32> {
        trading
            .day
            .values()
            .filter(|b| b.traded() && date < roll_date(self.rules.roll, b.contract, self.config.roll_days_before_expiry))
            .map(|b| b.contract)
            .min()
    }

    fn desired_units(&mut self, date: i32, target: f64, bar: &Bar, trading: &TradingDate) -> i64 {
        let equity = match trading.day.get(&self.contract) {
            Some(held) if self.units != 0 => self.equity + self.units as f64 * self.rules.unit_value() * (held.open - self.mark),
            _ => self.equity,
        };
        let margin = self.rules.margin(date, bar.open);
        let margin_units = (equity * self.config.max_margin_usage / margin.initial_per_unit) as i64;
        let step = self.rules.smallest_unit(date, self.config.current_products);
        let round = |units: i64| units / step * step;
        if self.margin_call {
            self.margin_call = false;
            let reduced = round(margin_units.min(self.units.abs())) * self.units.signum();
            if target.is_nan() || (target.signum() as i64 == self.units.signum() && target != 0.0) {
                return reduced;
            }
        }
        if target.is_nan() {
            return self.units;
        }
        let direction = if target > 0.0 {
            1
        } else if target < 0.0 {
            -1
        } else {
            0
        };
        if direction != self.blocked_direction {
            self.blocked_direction = 0;
        }
        if direction == 0 || self.blocked_direction == direction {
            return 0;
        }
        let leverage = target.abs().min(self.config.max_leverage);
        let wanted = (leverage * equity / (bar.open * self.rules.unit_value())) as i64;
        let size = round(wanted.min(margin_units).max(0)) * direction;
        self.apply_position_rules(size, equity)
    }

    fn apply_position_rules(&self, size: i64, equity: f64) -> i64 {
        if self.units == 0 || size.signum() != self.units.signum() {
            return size;
        }
        let change = (size - self.units).abs() as f64;
        if change < self.config.rebalance_band * self.units.abs() as f64 {
            return self.units;
        }
        let adding = size.abs() > self.units.abs();
        if adding && equity < self.trade_start && !self.config.allow_adding_to_losers {
            return self.units;
        }
        size
    }

    fn rebalance(&mut self, date: i32, trading: &TradingDate, contract: u32, desired: i64, previous: &BTreeMap<u32, f64>) {
        let target_bar = trading.day[&contract];
        if self.units != 0 && self.contract != contract {
            let held = trading.day[&self.contract];
            let exit_blocked = self.blocked(date, &held, self.units < 0, previous);
            let entry_blocked = desired != 0 && self.blocked(date, &target_bar, desired > 0, previous);
            if exit_blocked || entry_blocked {
                self.record(date, EventKind::Unfilled, self.contract, -self.units, held.open, 0.0);
                return;
            }
            let same_side = desired.signum() == self.units.signum();
            self.move_mark(held.open);
            let kind = if same_side { EventKind::Roll } else { EventKind::Trade };
            self.execute(date, 0, self.contract, held.open, kind);
            if desired != 0 {
                self.execute(date, desired, contract, target_bar.open, kind);
            }
            return;
        }
        if desired == self.units {
            return;
        }
        if self.blocked(date, &target_bar, desired > self.units, previous) {
            self.record(
                date,
                EventKind::Unfilled,
                contract,
                desired - self.units,
                target_bar.open,
                0.0,
            );
            return;
        }
        self.move_mark(target_bar.open);
        self.execute(date, desired, contract, target_bar.open, EventKind::Trade);
    }

    fn settle(&mut self, date: i32, trading: &TradingDate) {
        if self.units == 0 {
            self.peak = self.peak.max(self.equity);
            return;
        }
        if let Some(bar) = trading.day.get(&self.contract).filter(|b| b.mark() > 0.0) {
            self.move_mark(bar.mark());
        }
        self.peak = self.peak.max(self.equity);
        let Margin {
            maintenance_per_unit, ..
        } = self.rules.margin(date, self.mark);
        if self.equity < maintenance_per_unit * self.units.abs() as f64 {
            self.margin_call = true;
            self.record(date, EventKind::MarginCall, self.contract, self.units, self.mark, 0.0);
        }
    }
}
