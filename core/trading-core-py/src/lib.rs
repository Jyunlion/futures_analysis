use ::trading_core::{Bar, Config, Session, run, third_wednesday};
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

#[pyfunction]
fn expiry_date(contract_month: u32) -> PyResult<i32> {
    if !(1..=12).contains(&(contract_month % 100)) {
        return Err(PyValueError::new_err(format!("invalid contract month {contract_month}")));
    }
    Ok(third_wednesday(contract_month))
}

#[pymodule]
fn trading_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(expiry_date, m)?)?;
    m.add_class::<Market>()
}
