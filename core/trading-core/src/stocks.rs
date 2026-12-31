use crate::rules::{Rate, rate_on};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

const ROUNDING: f64 = 1e-6;

#[derive(Debug, Deserialize)]
struct Tick {
    below: f64,
    size: f64,
}

#[derive(Debug, Deserialize)]
struct StockRules {
    transaction_tax: f64,
    ticks: Vec<Tick>,
    price_limit: Vec<Rate>,
}

fn official() -> &'static StockRules {
    static RULES: OnceLock<StockRules> = OnceLock::new();
    RULES.get_or_init(|| serde_json::from_str(include_str!("../rules/twse.json")).expect("embedded rules are valid"))
}

impl StockRules {
    fn tick(&self, price: f64) -> f64 {
        self.ticks
            .iter()
            .find(|t| price < t.below)
            .map_or(self.ticks[self.ticks.len() - 1].size, |t| t.size)
    }

    fn limit_up(&self, date: i32, reference: f64) -> f64 {
        let raw = reference * (1.0 + rate_on(&self.price_limit, date));
        let tick = self.tick(raw);
        (raw / tick + ROUNDING).floor() * tick
    }

    fn limit_down(&self, date: i32, reference: f64) -> f64 {
        let raw = reference * (1.0 - rate_on(&self.price_limit, date));
        let tick = self.tick(raw);
        (raw / tick - ROUNDING).ceil() * tick
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StockBar {
    pub date: i32,
    pub stock: u32,
    pub open: f64,
    pub close: f64,
    pub volume: i64,
    pub cash_dividend: f64,
    pub share_ratio: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StockConfig {
    pub initial_capital: f64,
    pub exposure: f64,
    pub max_multiple: f64,
    pub commission_rate: f64,
    pub min_commission: f64,
    pub min_slippage_rate: f64,
    pub cost_multiplier: f64,
    pub dividend_tax_rate: f64,
    pub max_drawdown: f64,
}

impl Default for StockConfig {
    fn default() -> Self {
        Self {
            initial_capital: 1_000_000.0,
            exposure: 0.8,
            max_multiple: 2.0,
            commission_rate: 0.001425,
            min_commission: 20.0,
            min_slippage_rate: 0.001,
            cost_multiplier: 1.0,
            dividend_tax_rate: 0.0,
            max_drawdown: 0.35,
        }
    }
}

impl StockConfig {
    fn validate(&self) -> Result<(), String> {
        let positive = [self.initial_capital, self.exposure, self.max_drawdown];
        let not_negative = [
            self.commission_rate,
            self.min_commission,
            self.min_slippage_rate,
            self.cost_multiplier,
            self.dividend_tax_rate,
        ];
        if positive.iter().any(|v| v.is_nan() || *v <= 0.0) || not_negative.iter().any(|v| v.is_nan() || *v < 0.0) {
            return Err("capital, exposure and drawdown must be positive and costs must not be negative".into());
        }
        if self.exposure > 1.0 || self.max_drawdown > 1.0 || self.dividend_tax_rate > 1.0 || self.max_multiple < 1.0 {
            return Err("exposure, drawdown and dividend tax must be at most 1 and max_multiple at least 1".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StockEventKind {
    Buy,
    Sell,
    Unfilled,
    Delisted,
    DrawdownHalt,
}

impl StockEventKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Buy => "buy",
            Self::Sell => "sell",
            Self::Unfilled => "unfilled",
            Self::Delisted => "delisted",
            Self::DrawdownHalt => "drawdown_halt",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StockEvent {
    pub date: i32,
    pub kind: StockEventKind,
    pub stock: u32,
    pub shares: i64,
    pub price: f64,
    pub cost: f64,
}

#[derive(Clone, Debug)]
pub struct StockDay {
    pub date: i32,
    pub equity: f64,
    pub invested: f64,
    pub holdings: usize,
    pub cost: f64,
}

#[derive(Debug, Default)]
pub struct StockReport {
    pub daily: Vec<StockDay>,
    pub events: Vec<StockEvent>,
}

struct Account<'a> {
    config: &'a StockConfig,
    rules: &'a StockRules,
    cash: f64,
    peak: f64,
    shares: BTreeMap<u32, i64>,
    references: BTreeMap<u32, f64>,
    orders: BTreeMap<u32, i64>,
    cost_today: f64,
    halted: bool,
    events: Vec<StockEvent>,
}

pub fn target_weights(kept: &BTreeMap<u32, f64>, added: usize, config: &StockConfig) -> (BTreeMap<u32, f64>, f64) {
    let target = config.exposure / (kept.len() + added).max(1) as f64;
    let trimmed: BTreeMap<u32, f64> = kept
        .iter()
        .map(|(&stock, &weight)| (stock, weight.min(config.max_multiple * target)))
        .collect();
    let room = config.exposure - target * added as f64;
    let held: f64 = trimmed.values().sum();
    let shrink = if held > room { room / held } else { 1.0 };
    (
        trimmed.into_iter().map(|(stock, weight)| (stock, weight * shrink)).collect(),
        target,
    )
}

pub fn run_stocks(bars: &[StockBar], baskets: &BTreeMap<i32, Vec<u32>>, config: &StockConfig) -> Result<StockReport, String> {
    config.validate()?;
    let mut dates: BTreeMap<i32, BTreeMap<u32, StockBar>> = BTreeMap::new();
    let mut last_dates: BTreeMap<u32, i32> = BTreeMap::new();
    for bar in bars {
        if !(bar.open > 0.0 && bar.close > 0.0 && bar.share_ratio > 0.0 && bar.cash_dividend.is_finite()) {
            return Err(format!("invalid bar for stock {} on {}", bar.stock, bar.date));
        }
        if dates.entry(bar.date).or_default().insert(bar.stock, *bar).is_some() {
            return Err(format!("duplicate bar for stock {} on {}", bar.stock, bar.date));
        }
        let last = last_dates.entry(bar.stock).or_insert(bar.date);
        *last = (*last).max(bar.date);
    }
    if let Some(stock) = baskets.values().flatten().find(|stock| !last_dates.contains_key(stock)) {
        return Err(format!("no prices for stock {stock}"));
    }
    let mut account = Account::new(config, official());
    let mut report = StockReport::default();
    let mut decision: Option<&Vec<u32>> = None;
    for (&date, today) in &dates {
        account.cost_today = 0.0;
        account.apply_corporate_actions(today);
        if let Some(basket) = decision.filter(|_| !account.halted) {
            account.plan(basket);
        }
        account.trade(date, today, &last_dates);
        account
            .references
            .extend(today.iter().map(|(&stock, bar)| (stock, bar.close)));
        report.daily.push(account.settle(date));
        decision = baskets.get(&date);
    }
    report.events = account.events;
    Ok(report)
}

fn whole_shares(count: i64, ratio: f64) -> i64 {
    (count as f64 * ratio + ROUNDING).floor() as i64
}

impl<'a> Account<'a> {
    fn new(config: &'a StockConfig, rules: &'a StockRules) -> Self {
        Self {
            config,
            rules,
            cash: config.initial_capital,
            peak: config.initial_capital,
            shares: BTreeMap::new(),
            references: BTreeMap::new(),
            orders: BTreeMap::new(),
            cost_today: 0.0,
            halted: false,
            events: Vec::new(),
        }
    }

    fn invested(&self) -> f64 {
        self.shares
            .iter()
            .map(|(stock, &count)| count as f64 * self.references[stock])
            .sum()
    }

    fn apply_corporate_actions(&mut self, today: &BTreeMap<u32, StockBar>) {
        for (stock, bar) in today {
            let Some(reference) = self.references.get_mut(stock) else {
                continue;
            };
            *reference = (*reference - bar.cash_dividend) / bar.share_ratio;
            if let Some(order) = self.orders.get_mut(stock) {
                *order = order.signum() * whole_shares(order.abs(), bar.share_ratio);
            }
            let Some(count) = self.shares.get_mut(stock) else {
                continue;
            };
            let taxed = bar.cash_dividend.max(0.0) * self.config.dividend_tax_rate;
            self.cash += *count as f64 * (bar.cash_dividend - taxed);
            if bar.share_ratio != 1.0 {
                let exact = *count as f64 * bar.share_ratio;
                *count = whole_shares(*count, bar.share_ratio);
                self.cash += (exact - *count as f64) * *reference;
            }
        }
        self.shares.retain(|_, count| *count > 0);
        self.orders.retain(|_, count| *count != 0);
    }

    fn plan(&mut self, basket: &[u32]) {
        let equity = self.cash + self.invested();
        let chosen: BTreeSet<u32> = basket
            .iter()
            .copied()
            .filter(|stock| self.references.contains_key(stock))
            .collect();
        let kept: BTreeMap<u32, f64> = self
            .shares
            .iter()
            .filter(|(stock, _)| chosen.contains(stock))
            .map(|(&stock, &count)| (stock, count as f64 * self.references[&stock] / equity))
            .collect();
        let (weights, target) = target_weights(&kept, chosen.len() - kept.len(), self.config);
        self.orders.clear();
        for (&stock, &count) in &self.shares {
            let excess = match weights.get(&stock) {
                Some(weight) => ((kept[&stock] - weight) * equity / self.references[&stock]).floor() as i64,
                None => count,
            };
            if excess > 0 {
                self.orders.insert(stock, -excess);
            }
        }
        for &stock in chosen.iter().filter(|stock| !kept.contains_key(stock)) {
            let count = (target * equity / self.references[&stock]).floor() as i64;
            if count > 0 {
                self.orders.insert(stock, count);
            }
        }
    }

    fn trade(&mut self, date: i32, today: &BTreeMap<u32, StockBar>, last_dates: &BTreeMap<u32, i32>) {
        let (sales, purchases): (Vec<_>, Vec<_>) = self.orders.iter().map(|(&s, &n)| (s, n)).partition(|&(_, count)| count < 0);
        for (stock, count) in sales.into_iter().chain(purchases) {
            let reference = self.references.get(&stock).copied().unwrap_or(0.0);
            if last_dates[&stock] < date {
                if count < 0 {
                    self.fill(date, StockEventKind::Delisted, stock, count, reference);
                }
                self.orders.remove(&stock);
                continue;
            }
            let fillable = today.get(&stock).filter(|bar| {
                bar.volume > 0
                    && if count > 0 {
                        bar.open < self.rules.limit_up(date, reference) - ROUNDING
                    } else {
                        bar.open > self.rules.limit_down(date, reference) + ROUNDING
                    }
            });
            let Some(bar) = fillable else {
                self.record(date, StockEventKind::Unfilled, stock, count, 0.0, 0.0);
                continue;
            };
            let kind = if count > 0 {
                StockEventKind::Buy
            } else {
                StockEventKind::Sell
            };
            self.fill(date, kind, stock, count, bar.open);
            self.orders.remove(&stock);
        }
    }

    fn costs(&self, count: i64, price: f64) -> f64 {
        let amount = count.abs() as f64 * price;
        let slippage = (self.rules.tick(price) / price).max(self.config.min_slippage_rate) * amount;
        let tax = if count < 0 { self.rules.transaction_tax * amount } else { 0.0 };
        let commission = (self.config.commission_rate * amount).max(self.config.min_commission);
        self.config.cost_multiplier * (commission + tax + slippage)
    }

    fn affordable(&self, count: i64, price: f64) -> i64 {
        let mut count = count;
        while count > 0 {
            let excess = count as f64 * price + self.costs(count, price) - self.cash;
            if excess <= 0.0 {
                break;
            }
            count -= ((excess / price).ceil() as i64).max(1);
        }
        count.max(0)
    }

    fn fill(&mut self, date: i32, kind: StockEventKind, stock: u32, wanted: i64, price: f64) {
        let count = if wanted > 0 { self.affordable(wanted, price) } else { wanted };
        if count == 0 {
            self.record(date, StockEventKind::Unfilled, stock, wanted, 0.0, 0.0);
            return;
        }
        let cost = self.costs(count, price);
        self.cash -= count as f64 * price + cost;
        self.cost_today += cost;
        let held = self.shares.entry(stock).or_insert(0);
        *held += count;
        if *held == 0 {
            self.shares.remove(&stock);
        }
        self.record(date, kind, stock, count, price, cost);
    }

    fn record(&mut self, date: i32, kind: StockEventKind, stock: u32, shares: i64, price: f64, cost: f64) {
        self.events.push(StockEvent {
            date,
            kind,
            stock,
            shares,
            price,
            cost,
        });
    }

    fn settle(&mut self, date: i32) -> StockDay {
        let invested = self.invested();
        let equity = self.cash + invested;
        self.peak = self.peak.max(equity);
        if !self.halted && equity <= self.peak * (1.0 - self.config.max_drawdown) {
            self.halted = true;
            self.orders = self.shares.iter().map(|(&stock, &count)| (stock, -count)).collect();
            self.record(date, StockEventKind::DrawdownHalt, 0, 0, 0.0, 0.0);
        }
        StockDay {
            date,
            equity,
            invested,
            holdings: self.shares.len(),
            cost: self.cost_today,
        }
    }
}
