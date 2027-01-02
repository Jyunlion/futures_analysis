use ::trading_core::{
    Bar, Config, MarketName, Session, StockBar, StockConfig, official, roll_date, run, run_stocks, third_wednesday,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

#[pyclass(frozen)]
struct Market {
    bars: Vec<Bar>,
}

#[pymethods]
impl Market {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        date: Vec<i32>,
        is_night: Vec<bool>,
        contract: Vec<u32>,
        open: Vec<f64>,
        high: Vec<f64>,
        low: Vec<f64>,
        close: Vec<f64>,
        settlement: Vec<f64>,
        volume: Vec<i64>,
    ) -> PyResult<Self> {
        let n = date.len();
        let lengths = [
            is_night.len(),
            contract.len(),
            open.len(),
            high.len(),
            low.len(),
            close.len(),
            settlement.len(),
            volume.len(),
        ];
        if lengths.iter().any(|&len| len != n) {
            return Err(PyValueError::new_err("columns must have the same length"));
        }
        let bars = (0..n)
            .map(|i| Bar {
                date: date[i],
                session: if is_night[i] { Session::Night } else { Session::Day },
                contract: contract[i],
                open: open[i],
                high: high[i],
                low: low[i],
                close: close[i],
                settlement: settlement[i],
                volume: volume[i],
            })
            .collect();
        Ok(Self { bars })
    }

    #[pyo3(signature = (dates, targets, config_json, start=0, end=99991231))]
    fn backtest<'py>(
        &self,
        py: Python<'py>,
        dates: Vec<i32>,
        targets: Vec<f64>,
        config_json: &str,
        start: i32,
        end: i32,
    ) -> PyResult<Bound<'py, PyDict>> {
        if dates.len() != targets.len() {
            return Err(PyValueError::new_err("dates and targets must have the same length"));
        }
        let config: Config = serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let plan: BTreeMap<i32, f64> = dates.into_iter().zip(targets).collect();
        let report = py
            .detach(|| {
                let window: Vec<Bar> = self
                    .bars
                    .iter()
                    .filter(|b| b.date >= start && b.date <= end)
                    .copied()
                    .collect();
                run(&window, &plan, &config)
            })
            .map_err(PyValueError::new_err)?;
        let out = PyDict::new(py);
        out.set_item("date", report.daily.iter().map(|d| d.date).collect::<Vec<_>>())?;
        out.set_item("equity", report.daily.iter().map(|d| d.equity).collect::<Vec<_>>())?;
        out.set_item("units", report.daily.iter().map(|d| d.units).collect::<Vec<_>>())?;
        out.set_item("contract", report.daily.iter().map(|d| d.contract).collect::<Vec<_>>())?;
        out.set_item("cost", report.daily.iter().map(|d| d.cost).collect::<Vec<_>>())?;
        let events: Vec<_> = report
            .events
            .iter()
            .map(|e| (e.date, e.kind.name(), e.contract, e.units, e.price, e.cost))
            .collect();
        out.set_item("events", events)?;
        Ok(out)
    }
}

#[pyclass(frozen)]
struct StockMarket {
    bars: Vec<StockBar>,
}

#[pymethods]
impl StockMarket {
    #[new]
    fn new(
        date: Vec<i32>,
        stock: Vec<u32>,
        open: Vec<f64>,
        close: Vec<f64>,
        volume: Vec<i64>,
        cash_dividend: Vec<f64>,
        share_ratio: Vec<f64>,
    ) -> PyResult<Self> {
        let n = date.len();
        let lengths = [
            stock.len(),
            open.len(),
            close.len(),
            volume.len(),
            cash_dividend.len(),
            share_ratio.len(),
        ];
        if lengths.iter().any(|&len| len != n) {
            return Err(PyValueError::new_err("columns must have the same length"));
        }
        let bars = (0..n)
            .map(|i| StockBar {
                date: date[i],
                stock: stock[i],
                open: open[i],
                close: close[i],
                volume: volume[i],
                cash_dividend: cash_dividend[i],
                share_ratio: share_ratio[i],
            })
            .collect();
        Ok(Self { bars })
    }

    fn backtest<'py>(
        &self,
        py: Python<'py>,
        dates: Vec<i32>,
        baskets: Vec<Vec<u32>>,
        config_json: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        if dates.len() != baskets.len() {
            return Err(PyValueError::new_err("dates and baskets must have the same length"));
        }
        let config: StockConfig = serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let plan: BTreeMap<i32, Vec<u32>> = dates.into_iter().zip(baskets).collect();
        let report = py
            .detach(|| run_stocks(&self.bars, &plan, &config))
            .map_err(PyValueError::new_err)?;
        let out = PyDict::new(py);
        out.set_item("date", report.daily.iter().map(|d| d.date).collect::<Vec<_>>())?;
        out.set_item("equity", report.daily.iter().map(|d| d.equity).collect::<Vec<_>>())?;
        out.set_item("invested", report.daily.iter().map(|d| d.invested).collect::<Vec<_>>())?;
        out.set_item("holdings", report.daily.iter().map(|d| d.holdings).collect::<Vec<_>>())?;
        out.set_item("cost", report.daily.iter().map(|d| d.cost).collect::<Vec<_>>())?;
        let events: Vec<_> = report
            .events
            .iter()
            .map(|e| (e.date, e.kind.name(), e.stock, e.shares, e.price, e.cost))
            .collect();
        out.set_item("events", events)?;
        Ok(out)
    }
}

fn check_month(contract_month: u32) -> PyResult<()> {
    if (1..=12).contains(&(contract_month % 100)) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!("invalid contract month {contract_month}")))
}

#[pyfunction]
fn expiry_date(contract_month: u32) -> PyResult<i32> {
    check_month(contract_month)?;
    Ok(third_wednesday(contract_month))
}

#[pyfunction]
fn gold_roll_date(contract_month: u32) -> PyResult<i32> {
    check_month(contract_month)?;
    Ok(roll_date(official(MarketName::Gold).roll, contract_month, 0))
}

#[pymodule]
fn trading_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(expiry_date, m)?)?;
    m.add_function(wrap_pyfunction!(gold_roll_date, m)?)?;
    m.add_class::<Market>()?;
    m.add_class::<StockMarket>()
}
