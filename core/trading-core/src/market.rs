use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Session {
    Night,
    Day,
}

#[derive(Clone, Copy, Debug)]
pub struct Bar {
    pub date: i32,
    pub session: Session,
    pub contract: u32,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub settlement: f64,
    pub volume: i64,
}

impl Bar {
    pub fn traded(&self) -> bool {
        self.volume > 0 && self.open > 0.0
    }

    pub fn mark(&self) -> f64 {
        if self.settlement > 0.0 { self.settlement } else { self.close }
    }

    pub fn blocks_order(&self, buying: bool, previous_mark: f64, limit: f64) -> bool {
        if !self.traded() {
            return true;
        }
        let one_price = self.high == self.low;
        let change = self.open / previous_mark - 1.0;
        let at_limit = if buying {
            change >= limit * 0.98
        } else {
            change <= -limit * 0.98
        };
        one_price && at_limit
    }
}

#[derive(Default)]
pub struct TradingDate {
    pub night: BTreeMap<u32, Bar>,
    pub day: BTreeMap<u32, Bar>,
}

pub fn group_by_date(bars: &[Bar]) -> Result<BTreeMap<i32, TradingDate>, String> {
    let mut dates: BTreeMap<i32, TradingDate> = BTreeMap::new();
    for bar in bars {
        let values = [bar.open, bar.high, bar.low, bar.close, bar.settlement];
        if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(format!("invalid price on {} {}", bar.date, bar.contract));
        }
        if bar.traded() && (bar.low > bar.open.min(bar.close) || bar.high < bar.open.max(bar.close)) {
            return Err(format!("inconsistent range on {} {}", bar.date, bar.contract));
        }
        let entry = dates.entry(bar.date).or_default();
        let side = match bar.session {
            Session::Night => &mut entry.night,
            Session::Day => &mut entry.day,
        };
        if side.insert(bar.contract, *bar).is_some() {
            return Err(format!("duplicate bar on {} {}", bar.date, bar.contract));
        }
    }
    Ok(dates)
}
