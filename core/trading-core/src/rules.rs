use serde::Deserialize;
use std::sync::OnceLock;

pub const PRODUCTS: usize = 3;
pub const UNIT_VALUE: f64 = 10.0;
pub const UNITS_PER_LOT: [i64; PRODUCTS] = [20, 5, 1];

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

pub fn official() -> &'static MarketRules {
    static RULES: OnceLock<MarketRules> = OnceLock::new();
    RULES.get_or_init(|| serde_json::from_str(include_str!("../rules/taifex.json")).expect("embedded rules are valid"))
}

fn rate_on(table: &[Rate], date: i32) -> f64 {
    table.iter().rev().find(|r| r.from <= date).unwrap_or(&table[0]).rate
}

impl MarketRules {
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
        let units = UNITS_PER_LOT[0] as f64;
        let notional = price * UNIT_VALUE;
        Margin {
            initial_per_unit: (period.initial / units).max(period.initial_rate * notional),
            maintenance_per_unit: (period.maintenance / units).max(period.maintenance_rate * notional),
        }
    }

    pub fn smallest_unit(&self, date: i32, current_products: bool) -> i64 {
        (0..PRODUCTS)
            .filter(|&i| current_products || self.products[i].listed <= date)
            .map(|i| UNITS_PER_LOT[i])
            .min()
            .unwrap_or(UNITS_PER_LOT[0])
    }
}

pub fn lots(units: i64) -> [i64; PRODUCTS] {
    let mut rest = units;
    UNITS_PER_LOT.map(|size| {
        let count = rest / size;
        rest %= size;
        count
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_units_into_largest_contracts() {
        assert_eq!(lots(47), [2, 1, 2]);
        assert_eq!(lots(-26), [-1, -1, -1]);
    }

    #[test]
    fn product_multipliers_match_units() {
        for (product, units) in official().products.iter().zip(UNITS_PER_LOT) {
            assert_eq!(product.multiplier as f64, units as f64 * UNIT_VALUE);
        }
    }

    #[test]
    fn uses_the_rate_of_the_day() {
        let rules = official();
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
        let periods = &official().margin;
        for pair in periods.windows(2) {
            assert!(pair[1].from > pair[0].until && pair[1].from - pair[0].until < 100);
        }
        assert_eq!(official().margin(20100601, 7500.0).initial_per_unit * 20.0, 77000.0);
    }

    #[test]
    fn micro_contract_only_after_listing() {
        let rules = official();
        assert_eq!(rules.smallest_unit(20000104, false), 20);
        assert_eq!(rules.smallest_unit(20240726, false), 5);
        assert_eq!(rules.smallest_unit(20240729, false), 1);
        assert_eq!(rules.smallest_unit(20000104, true), 1);
    }
}
