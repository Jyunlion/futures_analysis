use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MarketName {
    #[default]
    Taiex,
    Gold,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RollRule {
    BeforeThirdWednesday,
    DayOfMonth(i32),
}

#[derive(Clone, Debug, Deserialize)]
pub struct AssumedCosts {
    pub commission_per_lot: Vec<f64>,
    pub slippage_points: f64,
    pub slippage_rate: f64,
}

#[derive(Debug, Deserialize)]
pub struct Product {
    pub code: String,
    pub multiplier: i64,
    pub listed: i32,
}

#[derive(Debug, Deserialize)]
pub struct Rate {
    pub from: i32,
    pub rate: f64,
}

#[derive(Debug, Deserialize)]
pub struct MarginPeriod {
    pub from: i32,
    pub until: i32,
    #[serde(default)]
    pub initial: f64,
    #[serde(default)]
    pub maintenance: f64,
    #[serde(default)]
    pub initial_rate: f64,
    #[serde(default)]
    pub maintenance_rate: f64,
}

#[derive(Debug, Deserialize)]
pub struct MarketRules {
    pub roll: RollRule,
    pub assumed_costs: AssumedCosts,
    pub products: Vec<Product>,
    pub tax: Vec<Rate>,
    pub price_limit: Vec<Rate>,
    pub margin: Vec<MarginPeriod>,
}

#[derive(Clone, Copy, Debug)]
pub struct Margin {
    pub initial_per_unit: f64,
    pub maintenance_per_unit: f64,
}

pub fn official(market: MarketName) -> &'static MarketRules {
    static TAIEX: OnceLock<MarketRules> = OnceLock::new();
    static GOLD: OnceLock<MarketRules> = OnceLock::new();
    let (cell, text) = match market {
        MarketName::Taiex => (&TAIEX, include_str!("../rules/taifex.json")),
        MarketName::Gold => (&GOLD, include_str!("../rules/taifex_gold.json")),
    };
    cell.get_or_init(|| serde_json::from_str(text).expect("embedded rules are valid"))
}

pub(crate) fn rate_on(table: &[Rate], date: i32) -> f64 {
    table.iter().rev().find(|r| r.from <= date).unwrap_or(&table[0]).rate
}

impl MarketRules {
    pub fn unit_value(&self) -> f64 {
        self.smallest_multiplier() as f64
    }

    fn smallest_multiplier(&self) -> i64 {
        self.products[self.products.len() - 1].multiplier
    }

    pub fn units_per_lot(&self, product: usize) -> i64 {
        self.products[product].multiplier / self.smallest_multiplier()
    }

    pub fn no_lots(&self) -> Vec<i64> {
        vec![0; self.products.len()]
    }

    pub fn tax_rate(&self, date: i32) -> f64 {
        rate_on(&self.tax, date)
    }

    pub fn price_limit(&self, date: i32) -> f64 {
        rate_on(&self.price_limit, date)
    }

    pub fn margin(&self, date: i32, price: f64) -> Margin {
        let period = self
            .margin
            .iter()
            .find(|m| m.from <= date && date <= m.until)
            .unwrap_or(&self.margin[0]);
        let units = self.units_per_lot(0) as f64;
        let notional = price * self.unit_value();
        Margin {
            initial_per_unit: (period.initial / units).max(period.initial_rate * notional),
            maintenance_per_unit: (period.maintenance / units).max(period.maintenance_rate * notional),
        }
    }

    pub fn smallest_unit(&self, date: i32, current_products: bool) -> i64 {
        (0..self.products.len())
            .filter(|&i| current_products || self.products[i].listed <= date)
            .map(|i| self.units_per_lot(i))
            .min()
            .unwrap_or(self.units_per_lot(0))
    }

    pub fn lots(&self, units: i64) -> Vec<i64> {
        let mut rest = units;
        (0..self.products.len())
            .map(|i| {
                let size = self.units_per_lot(i);
                let count = rest / size;
                rest %= size;
                count
            })
            .collect()
    }

    pub fn units_of(&self, lots: &[i64]) -> i64 {
        lots.iter().enumerate().map(|(i, count)| count * self.units_per_lot(i)).sum()
    }

    pub fn adjusted_lots(&self, held: &[i64], units: i64) -> Vec<i64> {
        let current = self.units_of(held);
        if current == 0 || units.signum() != current.signum() {
            return self.lots(units);
        }
        if units.abs() >= current.abs() {
            return add(held, &self.lots(units - current));
        }
        let direction = current.signum();
        let mut left = held.to_vec();
        let mut rest = (current - units).abs();
        for (i, count) in left.iter_mut().enumerate() {
            let size = self.units_per_lot(i);
            let closed = count.abs().min(rest / size);
            *count -= closed * direction;
            rest -= closed * size;
        }
        match (0..left.len()).rev().find(|&i| rest > 0 && left[i] != 0) {
            Some(split) => {
                left[split] -= direction;
                add(&left, &self.lots((self.units_per_lot(split) - rest) * direction))
            }
            None => left,
        }
    }
}

fn add(first: &[i64], second: &[i64]) -> Vec<i64> {
    first.iter().zip(second).map(|(a, b)| a + b).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn taiex() -> &'static MarketRules {
        official(MarketName::Taiex)
    }

    fn lots(units: i64) -> Vec<i64> {
        taiex().lots(units)
    }

    fn adjusted_lots<const N: usize>(held: [i64; N], units: i64) -> Vec<i64> {
        taiex().adjusted_lots(&held, units)
    }

    #[test]
    fn splits_units_into_largest_contracts() {
        assert_eq!(lots(47), [2, 1, 2]);
        assert_eq!(lots(-26), [-1, -1, -1]);
    }

    #[test]
    fn adding_keeps_the_contracts_already_held() {
        assert_eq!(adjusted_lots([0, 3, 4], 20), [0, 3, 5]);
        assert_eq!(adjusted_lots([0, -3, -4], -20), [0, -3, -5]);
    }

    #[test]
    fn reducing_closes_held_contracts_and_splits_one_only_when_needed() {
        assert_eq!(adjusted_lots([0, 3, 5], 19), [0, 3, 4]);
        assert_eq!(adjusted_lots([1, 0, 0], 19), [0, 3, 4]);
        assert_eq!(adjusted_lots([0, 2, 3], 9), [0, 1, 4]);
    }

    #[test]
    fn reversing_or_opening_uses_the_largest_contracts() {
        assert_eq!(adjusted_lots([0, 3, 5], -26), [-1, -1, -1]);
        assert_eq!(adjusted_lots([0, 0, 0], 47), [2, 1, 2]);
        assert_eq!(adjusted_lots([0, 3, 5], 0), [0, 0, 0]);
    }

    #[test]
    fn adjusted_lots_always_add_up_without_opposite_positions() {
        for start in -60..=60 {
            for middle in -60..=60 {
                let held = taiex().adjusted_lots(&lots(start), middle);
                for end in [-41, -7, 0, 3, 19, 20, 44] {
                    let after = taiex().adjusted_lots(&held, end);
                    assert_eq!(taiex().units_of(&after), end);
                    assert!(after.iter().all(|&count| count * end.signum() >= 0));
                }
            }
        }
    }

    #[test]
    fn product_multipliers_match_units() {
        assert_eq!((0..3).map(|i| taiex().units_per_lot(i)).collect::<Vec<_>>(), [20, 5, 1]);
        assert_eq!(taiex().unit_value(), 10.0);
    }

    #[test]
    fn uses_the_rate_of_the_day() {
        let rules = taiex();
        assert_eq!(rules.tax_rate(20000429), 0.0005);
        assert_eq!(rules.tax_rate(20000502), 0.00025);
        assert_eq!(rules.tax_rate(20051230), 0.00025);
        assert_eq!(rules.tax_rate(20081003), 0.0001);
        assert_eq!(rules.tax_rate(20081006), 0.00004);
        assert_eq!(rules.tax_rate(20130401), 0.00002);
        assert_eq!(rules.price_limit(20150529), 0.07);
        assert_eq!(rules.price_limit(20150601), 0.10);
    }

    #[test]
    fn margin_periods_are_contiguous() {
        let periods = &taiex().margin;
        for pair in periods.windows(2) {
            assert!(pair[1].from > pair[0].until && pair[1].from - pair[0].until < 100);
        }
        assert_eq!(taiex().margin(20100601, 7500.0).initial_per_unit * 20.0, 77000.0);
    }

    #[test]
    fn micro_contract_only_after_listing() {
        let rules = taiex();
        assert_eq!(rules.smallest_unit(20000104, false), 20);
        assert_eq!(rules.smallest_unit(20240726, false), 5);
        assert_eq!(rules.smallest_unit(20240729, false), 1);
        assert_eq!(rules.smallest_unit(20000104, true), 1);
    }

    #[test]
    fn gold_uses_its_own_contract_sizes_and_tax() {
        let gold = official(MarketName::Gold);
        assert_eq!(gold.unit_value(), 10.0);
        assert_eq!(gold.lots(27), [2, 7]);
        assert_eq!(gold.adjusted_lots(&[2, 0], 15), [1, 5]);
        assert_eq!(gold.tax_rate(20080128), 0.0000025);
        assert_eq!(gold.smallest_unit(20080128, false), 10);
        assert!((gold.margin(20100104, 4000.0).initial_per_unit - 6000.0).abs() < 1e-9);
    }
}
