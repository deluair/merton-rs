//! Zero-dependency CSV and structured JSON I/O utilities for empirical panels and outputs.
//!
//! Supports RFC-4180 CSV reading/writing, minimal zero-dependency JSON serialization,
//! and typed record schemas matching firm-month credit panels as well as public empirical
//! datasets (SEC EDGAR `corporate_debt_at_risk`, UST yield curve, CBOE VIX, FDIC Call Reports).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::thread;

use crate::error::{require_non_negative, MertonError, Result};
use crate::math::resolve_thread_count;

/// In-memory tabular representation of a parsed CSV file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names in file order.
    pub headers: Vec<String>,
    /// Data rows, each guaranteed to have `headers.len()` fields.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Builds a lookup map from column header name to 0-based column index.
    pub fn header_index(&self) -> HashMap<&str, usize> {
        self.headers
            .iter()
            .enumerate()
            .map(|(i, h)| (h.as_str(), i))
            .collect()
    }
}

/// Formatting options for CSV output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvWriteOptions {
    /// Field delimiter byte (default `b','`).
    pub delimiter: u8,
    /// Decimal digits for floating-point serialization (default `12`).
    pub precision: usize,
}

impl Default for CsvWriteOptions {
    fn default() -> Self {
        Self {
            delimiter: b',',
            precision: 12,
        }
    }
}

/// Minimal zero-dependency JSON object/array builder.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JsonWriter {
    buffer: String,
    depth: usize,
    pretty: bool,
    needs_comma: Vec<bool>,
}

impl JsonWriter {
    /// Creates a compact JSON writer.
    pub const fn new() -> Self {
        Self {
            buffer: String::new(),
            depth: 0,
            pretty: false,
            needs_comma: Vec::new(),
        }
    }

    /// Creates a pretty-printed JSON writer (2-space indentation).
    pub const fn pretty() -> Self {
        Self {
            buffer: String::new(),
            depth: 0,
            pretty: true,
            needs_comma: Vec::new(),
        }
    }

    /// Consumes the writer and returns the accumulated JSON string.
    pub fn into_string(self) -> String {
        self.buffer
    }

    /// Escapes a string literal according to RFC 8259.
    pub fn escape_str(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn write_indent(&mut self) {
        if self.pretty {
            self.buffer.push('\n');
            for _ in 0..(self.depth * 2) {
                self.buffer.push(' ');
            }
        }
    }

    fn before_entry(&mut self) {
        if let Some(flag) = self.needs_comma.last_mut() {
            if *flag {
                self.buffer.push(',');
            }
            *flag = true;
            self.write_indent();
        }
    }

    /// Begins a JSON object `{`.
    pub fn begin_object(&mut self) -> &mut Self {
        self.before_entry();
        self.buffer.push('{');
        self.depth += 1;
        self.needs_comma.push(false);
        self
    }

    /// Begins a JSON object as the value of `key` inside an enclosing object.
    pub fn begin_object_field(&mut self, key: &str) -> &mut Self {
        self.write_key(key);
        self.buffer.push('{');
        self.depth += 1;
        self.needs_comma.push(false);
        self
    }

    /// Ends the current JSON object `}`.
    pub fn end_object(&mut self) -> &mut Self {
        let had_items = self.needs_comma.pop().unwrap_or(false);
        self.depth = self.depth.saturating_sub(1);
        if had_items && self.pretty {
            self.write_indent();
        }
        self.buffer.push('}');
        self
    }

    /// Begins a JSON array `[`.
    pub fn begin_array(&mut self) -> &mut Self {
        self.before_entry();
        self.buffer.push('[');
        self.depth += 1;
        self.needs_comma.push(false);
        self
    }

    /// Begins a JSON array as the value of `key` inside an enclosing object.
    pub fn begin_array_field(&mut self, key: &str) -> &mut Self {
        self.write_key(key);
        self.buffer.push('[');
        self.depth += 1;
        self.needs_comma.push(false);
        self
    }

    /// Ends the current JSON array `]`.
    pub fn end_array(&mut self) -> &mut Self {
        let had_items = self.needs_comma.pop().unwrap_or(false);
        self.depth = self.depth.saturating_sub(1);
        if had_items && self.pretty {
            self.write_indent();
        }
        self.buffer.push(']');
        self
    }

    fn write_key(&mut self, key: &str) {
        self.before_entry();
        self.buffer.push_str(&Self::escape_str(key));
        self.buffer.push(':');
        if self.pretty {
            self.buffer.push(' ');
        }
    }

    /// Writes a `"key": "value"` string field.
    pub fn field_str(&mut self, key: &str, value: &str) -> &mut Self {
        self.write_key(key);
        self.buffer.push_str(&Self::escape_str(value));
        self
    }

    /// Writes a `"key": number` floating-point field (`null` if non-finite per RFC 8259).
    pub fn field_f64(&mut self, key: &str, value: f64) -> &mut Self {
        self.write_key(key);
        if value.is_finite() {
            self.buffer.push_str(&format!("{value:.16e}"));
        } else {
            self.buffer.push_str("null");
        }
        self
    }

    /// Writes a `"key": number` field with clean standard decimal formatting when moderate
    /// while preserving full IEEE-754 `f64` significant digits (no 12-decimal truncation).
    pub fn field_f64_clean(&mut self, key: &str, value: f64) -> &mut Self {
        self.write_key(key);
        if value.is_finite() {
            let abs = value.abs();
            if abs == 0.0 {
                self.buffer.push_str("0.0");
            } else if (1e-1..1e9).contains(&abs) {
                self.buffer.push_str(&format!("{value:.15}"));
            } else {
                self.buffer.push_str(&format!("{value:.16e}"));
            }
        } else {
            self.buffer.push_str("null");
        }
        self
    }

    /// Writes a `"key": integer` unsigned field.
    pub fn field_usize(&mut self, key: &str, value: usize) -> &mut Self {
        self.write_key(key);
        self.buffer.push_str(&value.to_string());
        self
    }

    /// Writes a `"key": integer` `u64` field.
    pub fn field_u64(&mut self, key: &str, value: u64) -> &mut Self {
        self.write_key(key);
        self.buffer.push_str(&value.to_string());
        self
    }

    /// Writes a `"key": bool` field.
    pub fn field_bool(&mut self, key: &str, value: bool) -> &mut Self {
        self.write_key(key);
        self.buffer.push_str(if value { "true" } else { "false" });
        self
    }

    /// Writes a `"key": null` field.
    pub fn field_null(&mut self, key: &str) -> &mut Self {
        self.write_key(key);
        self.buffer.push_str("null");
        self
    }

    /// Writes an array element `f64` (`null` if non-finite).
    pub fn elem_f64(&mut self, value: f64) -> &mut Self {
        self.before_entry();
        if value.is_finite() {
            self.buffer.push_str(&format!("{value:.12}"));
        } else {
            self.buffer.push_str("null");
        }
        self
    }
}

/// Single firm-month observation for Merton / Bharath–Shumway KMV panel estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct FirmMonthRecord {
    /// Unique firm identifier (e.g., CIK, ticker, or synthetic integer ID).
    pub firm_id: String,
    /// Period index or date string (e.g., `YYYY-MM`).
    pub period: String,
    /// Market value of equity `E`.
    pub equity: f64,
    /// Observed equity volatility `sigma_E` (optional for iterative KMV series).
    pub equity_vol: Option<f64>,
    /// Short-term debt (debt in current liabilities).
    pub short_term_debt: f64,
    /// Long-term debt.
    pub long_term_debt: f64,
    /// Continuously compounded risk-free rate `r`.
    pub risk_free_rate: f64,
    /// Continuous firm payout yield `delta`.
    pub payout_yield: f64,
    /// Forecasting / maturity horizon `T` in years.
    pub maturity: f64,
}

/// Aggregate SEC EDGAR corporate debt-at-risk annual record
/// (schema matching `corporate_debt_at_risk_real.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct EdgarDebtAtRiskRecord {
    /// Fiscal year.
    pub fiscal_year: u32,
    /// Number of eligible SEC EDGAR corporate filers.
    pub eligible_filers: u64,
    /// Number of filers with complete interest-coverage fields.
    pub covered_filers: u64,
    /// Coverage rate in percent.
    pub coverage_rate_pct: f64,
    /// Cross-sectional median interest coverage ratio (`EBIT / Interest Expense`).
    pub median_interest_coverage: f64,
    /// Share of covered filers with interest coverage below 1.0 (percent).
    pub share_below_1_pct: f64,
    /// Share of covered filers with interest coverage below 2.0 (percent).
    pub share_below_2_pct: f64,
    /// Share of covered filers with negative operating income (percent).
    pub share_negative_operating_income_pct: f64,
}

/// US Treasury yield curve observation (`ust_yield_curve_real.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct YieldCurveRecord {
    /// ISO date string (`YYYY-MM-DD`).
    pub date: String,
    /// Tenor label (e.g., `"1Y"`, `"2Y"`, `"5Y"`, `"10Y"`).
    pub tenor: String,
    /// Annualized yield in percent.
    pub yield_pct: f64,
}

/// CBOE VIX volatility index observation (`cboe_vix_real.csv`).
#[derive(Debug, Clone, PartialEq)]
pub struct VixRecord {
    /// ISO date string (`YYYY-MM-DD`).
    pub date: String,
    /// Closing VIX level (annualized implied volatility in percent).
    pub close: f64,
}

/// Parses a single RFC-4180 CSV line into fields, handling double-quoted fields and escaped `""`.
fn parse_csv_line(line: &str, line_num: usize, delimiter: char) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    let mut field_started = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == delimiter {
            fields.push(std::mem::take(&mut current));
            field_started = false;
        } else if ch == '"' && !field_started {
            in_quotes = true;
            field_started = true;
        } else {
            current.push(ch);
            field_started = true;
        }
    }

    if in_quotes {
        return Err(MertonError::CsvParse {
            line: line_num,
            message: "unterminated quoted field".to_string(),
        });
    }

    fields.push(current);
    Ok(fields)
}

/// Reads a UTF-8 CSV file into a [`CsvTable`] using buffered streaming.
pub fn read_csv_file(path: &Path) -> Result<CsvTable> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut headers: Option<Vec<String>> = None;
    let mut rows = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_num = idx + 1;
        let raw = line_res?;
        let trimmed_cr = raw.strip_suffix('\r').unwrap_or(&raw);
        let cleaned = if idx == 0 {
            trimmed_cr.strip_prefix('\u{feff}').unwrap_or(trimmed_cr)
        } else {
            trimmed_cr
        };

        if cleaned.trim().is_empty() {
            continue;
        }

        let fields = parse_csv_line(cleaned, line_num, ',')?;
        if let Some(ref hdrs) = headers {
            if fields.len() != hdrs.len() {
                return Err(MertonError::CsvParse {
                    line: line_num,
                    message: format!("expected {} columns, got {}", hdrs.len(), fields.len()),
                });
            }
            rows.push(fields);
        } else {
            if fields.is_empty() {
                return Err(MertonError::CsvParse {
                    line: line_num,
                    message: "empty CSV header".to_string(),
                });
            }
            headers = Some(fields.into_iter().map(|s| s.trim().to_string()).collect());
        }
    }

    match headers {
        Some(h) => Ok(CsvTable { headers: h, rows }),
        None => Err(MertonError::CsvParse {
            line: 1,
            message: "CSV input contains no header row".to_string(),
        }),
    }
}

/// Parses CSV text from an in-memory string slice into a [`CsvTable`].
pub fn parse_csv_str(input: &str) -> Result<CsvTable> {
    let mut headers: Option<Vec<String>> = None;
    let mut rows = Vec::new();

    for (idx, raw) in input.lines().enumerate() {
        let line_num = idx + 1;
        let trimmed_cr = raw.strip_suffix('\r').unwrap_or(raw);
        let cleaned = if idx == 0 {
            trimmed_cr.strip_prefix('\u{feff}').unwrap_or(trimmed_cr)
        } else {
            trimmed_cr
        };

        if cleaned.trim().is_empty() {
            continue;
        }

        let fields = parse_csv_line(cleaned, line_num, ',')?;
        if let Some(ref hdrs) = headers {
            if fields.len() != hdrs.len() {
                return Err(MertonError::CsvParse {
                    line: line_num,
                    message: format!("expected {} columns, got {}", hdrs.len(), fields.len()),
                });
            }
            rows.push(fields);
        } else {
            headers = Some(fields.into_iter().map(|s| s.trim().to_string()).collect());
        }
    }

    match headers {
        Some(h) => Ok(CsvTable { headers: h, rows }),
        None => Err(MertonError::CsvParse {
            line: 1,
            message: "CSV input contains no header row".to_string(),
        }),
    }
}

fn write_csv_field<W: Write>(writer: &mut W, field: &str, delim: u8) -> std::io::Result<()> {
    let delim_ch = delim as char;
    let needs_quote = field.contains(delim_ch)
        || field.contains('"')
        || field.contains('\n')
        || field.contains('\r');
    if needs_quote {
        writer.write_all(b"\"")?;
        for ch in field.chars() {
            if ch == '"' {
                writer.write_all(b"\"\"")?;
            } else {
                let mut buf = [0u8; 4];
                writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
        }
        writer.write_all(b"\"")
    } else {
        writer.write_all(field.as_bytes())
    }
}

/// Writes a [`CsvTable`] to disk using [`CsvWriteOptions`].
pub fn write_csv_file(path: &Path, table: &CsvTable, options: CsvWriteOptions) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let delim = options.delimiter;

    for (i, h) in table.headers.iter().enumerate() {
        if i > 0 {
            writer.write_all(&[delim])?;
        }
        write_csv_field(&mut writer, h, delim)?;
    }
    writer.write_all(b"\n")?;

    for (row_idx, row) in table.rows.iter().enumerate() {
        if row.len() != table.headers.len() {
            return Err(MertonError::CsvParse {
                line: row_idx + 2,
                message: format!(
                    "row width {} does not match header width {}",
                    row.len(),
                    table.headers.len()
                ),
            });
        }
        for (i, cell) in row.iter().enumerate() {
            if i > 0 {
                writer.write_all(&[delim])?;
            }
            write_csv_field(&mut writer, cell, delim)?;
        }
        writer.write_all(b"\n")?;
    }

    writer.flush()?;
    Ok(())
}

fn require_col(map: &HashMap<&str, usize>, col: &str) -> Result<usize> {
    map.get(col).copied().ok_or_else(|| MertonError::CsvParse {
        line: 1,
        message: format!("missing required column `{col}`"),
    })
}

fn parse_f64_cell(raw: &str, line: usize, col: &str) -> Result<f64> {
    let val = raw
        .trim()
        .parse::<f64>()
        .map_err(|_| MertonError::CsvParse {
            line,
            message: format!("invalid f64 in column `{col}`: `{raw}`"),
        })?;
    if !val.is_finite() {
        return Err(MertonError::CsvParse {
            line,
            message: format!("non-finite f64 in column `{col}`: `{raw}`"),
        });
    }
    Ok(val)
}

fn parse_u64_cell(raw: &str, line: usize, col: &str) -> Result<u64> {
    raw.trim()
        .parse::<u64>()
        .map_err(|_| MertonError::CsvParse {
            line,
            message: format!("invalid u64 in column `{col}`: `{raw}`"),
        })
}

fn parse_u32_cell(raw: &str, line: usize, col: &str) -> Result<u32> {
    raw.trim()
        .parse::<u32>()
        .map_err(|_| MertonError::CsvParse {
            line,
            message: format!("invalid u32 in column `{col}`: `{raw}`"),
        })
}

/// Parses firm-month structural credit records from a [`CsvTable`].
pub fn parse_firm_month_panel(table: &CsvTable) -> Result<Vec<FirmMonthRecord>> {
    let cols = table.header_index();
    let idx_firm = require_col(&cols, "firm_id")?;
    let idx_period = require_col(&cols, "period")?;
    let idx_equity = require_col(&cols, "equity")?;
    let idx_std = require_col(&cols, "short_term_debt")?;
    let idx_ltd = require_col(&cols, "long_term_debt")?;
    let idx_r = require_col(&cols, "risk_free_rate")?;
    let idx_vol = cols.get("equity_vol").copied();
    let idx_delta = cols.get("payout_yield").copied();
    let idx_t = cols.get("maturity").copied();

    let mut out = Vec::with_capacity(table.rows.len());
    for (i, row) in table.rows.iter().enumerate() {
        let line = i + 2;
        let equity_vol = match idx_vol {
            Some(c) if !row[c].trim().is_empty() => {
                Some(parse_f64_cell(&row[c], line, "equity_vol")?)
            }
            _ => None,
        };
        let payout_yield = match idx_delta {
            Some(c) if !row[c].trim().is_empty() => parse_f64_cell(&row[c], line, "payout_yield")?,
            _ => 0.0,
        };
        let maturity = match idx_t {
            Some(c) if !row[c].trim().is_empty() => parse_f64_cell(&row[c], line, "maturity")?,
            _ => 1.0,
        };
        out.push(FirmMonthRecord {
            firm_id: row[idx_firm].trim().to_string(),
            period: row[idx_period].trim().to_string(),
            equity: parse_f64_cell(&row[idx_equity], line, "equity")?,
            equity_vol,
            short_term_debt: parse_f64_cell(&row[idx_std], line, "short_term_debt")?,
            long_term_debt: parse_f64_cell(&row[idx_ltd], line, "long_term_debt")?,
            risk_free_rate: parse_f64_cell(&row[idx_r], line, "risk_free_rate")?,
            payout_yield,
            maturity,
        });
    }
    Ok(out)
}

/// Parses SEC EDGAR corporate debt-at-risk annual summary records from a [`CsvTable`].
pub fn parse_edgar_debt_at_risk(table: &CsvTable) -> Result<Vec<EdgarDebtAtRiskRecord>> {
    let cols = table.header_index();
    let idx_fy = require_col(&cols, "fiscal_year")?;
    let idx_elig = require_col(&cols, "eligible_filers")?;
    let idx_cov = require_col(&cols, "covered_filers")?;
    let idx_rate = require_col(&cols, "coverage_rate_pct")?;
    let idx_ic = require_col(&cols, "median_interest_coverage")?;
    let idx_b1 = require_col(&cols, "share_below_1_pct")?;
    let idx_b2 = require_col(&cols, "share_below_2_pct")?;
    let idx_neg = require_col(&cols, "share_negative_operating_income_pct")?;

    let mut out = Vec::with_capacity(table.rows.len());
    for (i, row) in table.rows.iter().enumerate() {
        let line = i + 2;
        out.push(EdgarDebtAtRiskRecord {
            fiscal_year: parse_u32_cell(&row[idx_fy], line, "fiscal_year")?,
            eligible_filers: parse_u64_cell(&row[idx_elig], line, "eligible_filers")?,
            covered_filers: parse_u64_cell(&row[idx_cov], line, "covered_filers")?,
            coverage_rate_pct: parse_f64_cell(&row[idx_rate], line, "coverage_rate_pct")?,
            median_interest_coverage: parse_f64_cell(
                &row[idx_ic],
                line,
                "median_interest_coverage",
            )?,
            share_below_1_pct: parse_f64_cell(&row[idx_b1], line, "share_below_1_pct")?,
            share_below_2_pct: parse_f64_cell(&row[idx_b2], line, "share_below_2_pct")?,
            share_negative_operating_income_pct: parse_f64_cell(
                &row[idx_neg],
                line,
                "share_negative_operating_income_pct",
            )?,
        });
    }
    Ok(out)
}

/// Parses US Treasury yield curve records (`ust_yield_curve_real.csv`) from a [`CsvTable`].
pub fn parse_yield_curve(table: &CsvTable) -> Result<Vec<YieldCurveRecord>> {
    let cols = table.header_index();
    let idx_date = require_col(&cols, "date")?;
    let idx_tenor = require_col(&cols, "tenor")?;
    let idx_yield = require_col(&cols, "yield_pct")?;

    let mut out = Vec::with_capacity(table.rows.len());
    for (i, row) in table.rows.iter().enumerate() {
        let line = i + 2;
        if row[idx_yield].trim().is_empty() {
            continue;
        }
        out.push(YieldCurveRecord {
            date: row[idx_date].trim().to_string(),
            tenor: row[idx_tenor].trim().to_string(),
            yield_pct: parse_f64_cell(&row[idx_yield], line, "yield_pct")?,
        });
    }
    Ok(out)
}

/// Writes a JSON string to `path`, creating parent directories as needed.
pub fn write_json_file(path: &Path, json: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(json.as_bytes())?;
    if !json.ends_with('\n') {
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Contiguous Structure-of-Arrays (SoA) structural credit dataset parsed via streaming CSV reader
/// with zero per-cell `String` allocations on unquoted lines.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatPanelData {
    /// Interned unique firm identifiers.
    pub firm_names: Vec<String>,
    /// Firm index for each row (`0..firm_names.len()`).
    pub firm_idx: Vec<usize>,
    /// Period labels per row (stored only when `retain_periods` is enabled).
    pub periods: Vec<String>,
    /// Market value of equity `E` (present when `has_equity` is true).
    pub equity: Vec<f64>,
    /// Equity volatility `sigma_E` (NaN when absent for a row).
    pub equity_vol: Vec<f64>,
    /// Debt face value / default point `F = STD + ltd_weight * LTD` (or direct `debt_face`).
    pub debt_face: Vec<f64>,
    /// Short-term debt (0.0 if only `debt_face` was provided).
    pub short_term_debt: Vec<f64>,
    /// Long-term debt (0.0 if only `debt_face` was provided).
    pub long_term_debt: Vec<f64>,
    /// Continuously compounded risk-free rate `r`.
    pub risk_free_rate: Vec<f64>,
    /// Continuous firm payout yield `delta`.
    pub payout_yield: Vec<f64>,
    /// Debt maturity / forecasting horizon `T`.
    pub maturity: Vec<f64>,
    /// Optional asset value `V` (for forward/parity datasets; empty if column absent).
    pub asset_value: Vec<f64>,
    /// Optional asset volatility `sigma_A` (empty if column absent).
    pub asset_vol: Vec<f64>,
    /// Optional physical asset drift `mu_A` (empty if column absent).
    pub asset_drift: Vec<f64>,
    /// Optional Black–Cox barrier `K` (empty if column absent).
    pub barrier: Vec<f64>,
    /// Optional Black–Cox barrier growth `gamma` (empty if column absent).
    pub barrier_growth: Vec<f64>,
    /// Optional Leland continuous annual coupon `C` (empty if column absent).
    pub coupon: Vec<f64>,
    /// Optional Leland–Toft aggregate debt principal `P` (empty if column absent).
    pub principal: Vec<f64>,
    /// Optional corporate tax rate `tau` (empty if column absent).
    pub tax_rate: Vec<f64>,
    /// Optional proportional bankruptcy cost `alpha` (empty if column absent).
    pub bankruptcy_cost: Vec<f64>,
    /// Optional trailing equity return for Bharath–Shumway naive DD (empty if column absent).
    pub trailing_equity_return: Vec<f64>,
    /// Count of rows with finite positive `equity_vol`.
    pub equity_vol_present_count: usize,
}

impl FlatPanelData {
    /// Total number of parsed rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.debt_face.len()
    }

    /// Whether the panel contains zero rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.debt_face.is_empty()
    }
}

/// Exact powers of ten `10^0..=10^22` (all exactly representable in IEEE-754 `f64`).
const POW10_EXACT: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

#[inline]
fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some((&b, rest)) = s.split_first() {
        if b.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((&b, rest)) = s.split_last() {
        if b.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

/// Bit-exact IEEE-754 `f64` decimal parser using Clinger's theorem (1990) for fast-path
/// decimals (`<= 15` digits, `<= 22` fractional places), falling back to `str::parse::<f64>()`
/// for scientific notation or wider literals.
#[inline]
fn parse_f64_bytes_fast(raw: &[u8], line: usize, col: &str) -> Result<f64> {
    let s = trim_ascii_bytes(raw);
    if !s.is_empty() {
        let mut idx = 0usize;
        let neg = match s[0] {
            b'-' => {
                idx = 1;
                true
            }
            b'+' => {
                idx = 1;
                false
            }
            _ => false,
        };
        let mut mant: u64 = 0;
        let mut digits = 0usize;
        let mut seen_dot = false;
        let mut frac = 0usize;
        let mut ok = true;
        for &b in &s[idx..] {
            if b.is_ascii_digit() {
                if digits < 15 {
                    mant = mant * 10 + u64::from(b - b'0');
                    digits += 1;
                    if seen_dot {
                        frac += 1;
                    }
                } else {
                    ok = false;
                    break;
                }
            } else if b == b'.' && !seen_dot {
                seen_dot = true;
            } else {
                ok = false;
                break;
            }
        }
        if ok && digits > 0 && frac < POW10_EXACT.len() {
            let abs_val = (mant as f64) / POW10_EXACT[frac];
            return Ok(if neg { -abs_val } else { abs_val });
        }
    }

    let text = std::str::from_utf8(raw).map_err(|_| MertonError::CsvParse {
        line,
        message: format!("invalid UTF-8 in column `{col}`"),
    })?;
    parse_f64_cell(text, line, col)
}

/// Scans an unquoted line in a single byte pass, returning `false` if a quote byte is seen.
#[inline]
fn split_unquoted_bytes(line: &[u8], out: &mut Vec<(usize, usize)>) -> bool {
    out.clear();
    let mut start = 0usize;
    for (i, &b) in line.iter().enumerate() {
        if b == b',' {
            out.push((start, i));
            start = i + 1;
        } else if b == b'"' {
            return false;
        }
    }
    out.push((start, line.len()));
    true
}

#[derive(Clone, Copy)]
struct PanelColIndices {
    n_cols: usize,
    firm: Option<usize>,
    period: Option<usize>,
    equity: Option<usize>,
    eq_vol: Option<usize>,
    debt_face: Option<usize>,
    std_debt: Option<usize>,
    ltd_debt: Option<usize>,
    r: Option<usize>,
    delta: Option<usize>,
    t: Option<usize>,
    v: Option<usize>,
    sa: Option<usize>,
    drift: Option<usize>,
    barrier: Option<usize>,
    barrier_ratio: Option<usize>,
    gamma: Option<usize>,
    coupon: Option<usize>,
    principal: Option<usize>,
    tax: Option<usize>,
    alpha: Option<usize>,
    ret: Option<usize>,
}

fn parse_panel_chunk(
    chunk: &[u8],
    start_line: usize,
    start_row_idx: usize,
    cols: PanelColIndices,
    ltd_weight: f64,
    retain_periods: bool,
) -> Result<FlatPanelData> {
    let mut data = FlatPanelData::default();
    if chunk.is_empty() {
        return Ok(data);
    }

    // Estimate row count from the first non-empty line to avoid repeated Vec doublings.
    let first_nl = chunk
        .iter()
        .position(|&b| b == b'\n')
        .unwrap_or(chunk.len());
    let est_rows = chunk.len() / first_nl.max(24) + 16;
    data.firm_idx.reserve(est_rows);
    data.short_term_debt.reserve(est_rows);
    data.long_term_debt.reserve(est_rows);
    data.debt_face.reserve(est_rows);
    data.equity_vol.reserve(est_rows);
    data.risk_free_rate.reserve(est_rows);
    data.payout_yield.reserve(est_rows);
    data.maturity.reserve(est_rows);
    if retain_periods {
        data.periods.reserve(est_rows);
    }
    if cols.equity.is_some() {
        data.equity.reserve(est_rows);
    }
    if cols.v.is_some() {
        data.asset_value.reserve(est_rows);
    }
    if cols.sa.is_some() {
        data.asset_vol.reserve(est_rows);
    }
    if cols.drift.is_some() {
        data.asset_drift.reserve(est_rows);
    }
    if cols.barrier.is_some() || cols.barrier_ratio.is_some() {
        data.barrier.reserve(est_rows);
    }
    if cols.gamma.is_some() {
        data.barrier_growth.reserve(est_rows);
    }
    if cols.coupon.is_some() {
        data.coupon.reserve(est_rows);
    }
    if cols.principal.is_some() {
        data.principal.reserve(est_rows);
    }
    if cols.tax.is_some() {
        data.tax_rate.reserve(est_rows);
    }
    if cols.alpha.is_some() {
        data.bankruptcy_cost.reserve(est_rows);
    }
    if cols.ret.is_some() {
        data.trailing_equity_return.reserve(est_rows);
    }

    let mut firm_lookup: HashMap<&[u8], usize> = HashMap::new();
    let mut saw_quoted_firm = false;
    let mut last_firm_bytes: &[u8] = &[];
    let mut last_firm_id = 0usize;
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(cols.n_cols);
    let mut owned_fields: Vec<String> = Vec::new();
    let mut line_num = start_line;
    let mut row_idx = start_row_idx;

    for raw_line in chunk.split(|&b| b == b'\n') {
        line_num += 1;
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if trim_ascii_bytes(line).is_empty() {
            continue;
        }

        let is_unquoted = split_unquoted_bytes(line, &mut spans);
        let field_count = if is_unquoted {
            spans.len()
        } else {
            let text = std::str::from_utf8(line).map_err(|_| MertonError::CsvParse {
                line: line_num,
                message: "invalid UTF-8 in quoted CSV row".to_string(),
            })?;
            owned_fields = parse_csv_line(text, line_num, ',')?;
            owned_fields.len()
        };

        if field_count != cols.n_cols {
            return Err(MertonError::CsvParse {
                line: line_num,
                message: format!("expected {} columns, got {field_count}", cols.n_cols),
            });
        }

        let field_bytes = |col: usize| -> &[u8] {
            if is_unquoted {
                let (a, b) = spans[col];
                &line[a..b]
            } else {
                owned_fields[col].as_bytes()
            }
        };

        // Zero-allocation single-entry cache for firm-sorted unquoted panels.
        let f_idx = if let Some(c) = cols.firm {
            if is_unquoted {
                let (a, b) = spans[c];
                let name = trim_ascii_bytes(&line[a..b]);
                if !last_firm_bytes.is_empty() && name == last_firm_bytes {
                    last_firm_id
                } else if let Some(&id) = firm_lookup.get(name) {
                    last_firm_bytes = name;
                    last_firm_id = id;
                    id
                } else {
                    let name_str =
                        std::str::from_utf8(name).map_err(|_| MertonError::CsvParse {
                            line: line_num,
                            message: "invalid UTF-8 in column `firm_id`".to_string(),
                        })?;
                    let id = if saw_quoted_firm {
                        if let Some(existing) = data.firm_names.iter().position(|n| n == name_str) {
                            existing
                        } else {
                            let new_id = data.firm_names.len();
                            data.firm_names.push(name_str.to_string());
                            new_id
                        }
                    } else {
                        let new_id = data.firm_names.len();
                        data.firm_names.push(name_str.to_string());
                        new_id
                    };
                    firm_lookup.insert(name, id);
                    last_firm_bytes = name;
                    last_firm_id = id;
                    id
                }
            } else {
                saw_quoted_firm = true;
                let name = owned_fields[c].trim();
                if let Some(id) = data.firm_names.iter().position(|existing| existing == name) {
                    id
                } else {
                    let id = data.firm_names.len();
                    data.firm_names.push(name.to_string());
                    id
                }
            }
        } else {
            let id = data.firm_names.len();
            data.firm_names.push(format!("ROW_{row_idx}"));
            id
        };
        data.firm_idx.push(f_idx);

        if retain_periods {
            if let Some(c) = cols.period {
                let pb = trim_ascii_bytes(field_bytes(c));
                let ps = std::str::from_utf8(pb).map_err(|_| MertonError::CsvParse {
                    line: line_num,
                    message: "invalid UTF-8 in column `period`".to_string(),
                })?;
                data.periods.push(ps.to_string());
            } else {
                data.periods.push(row_idx.to_string());
            }
        }

        let (std_val, ltd_val, f_val) = if let Some(c) = cols.debt_face {
            let f = parse_f64_bytes_fast(field_bytes(c), line_num, "debt_face")?;
            let s = match cols.std_debt {
                Some(sc) if !trim_ascii_bytes(field_bytes(sc)).is_empty() => {
                    parse_f64_bytes_fast(field_bytes(sc), line_num, "short_term_debt")?
                }
                _ => f,
            };
            let l = match cols.ltd_debt {
                Some(lc) if !trim_ascii_bytes(field_bytes(lc)).is_empty() => {
                    parse_f64_bytes_fast(field_bytes(lc), line_num, "long_term_debt")?
                }
                _ => 0.0,
            };
            (s, l, f)
        } else {
            let sc = cols.std_debt.unwrap_or(0);
            let lc = cols.ltd_debt.unwrap_or(0);
            let s = parse_f64_bytes_fast(field_bytes(sc), line_num, "short_term_debt")?;
            let l = parse_f64_bytes_fast(field_bytes(lc), line_num, "long_term_debt")?;
            (s, l, s + ltd_weight * l)
        };
        data.short_term_debt.push(std_val);
        data.long_term_debt.push(ltd_val);
        data.debt_face.push(f_val);

        if let Some(c) = cols.equity {
            data.equity
                .push(parse_f64_bytes_fast(field_bytes(c), line_num, "equity")?);
        }

        let eqv = match cols.eq_vol {
            Some(c) if !trim_ascii_bytes(field_bytes(c)).is_empty() => {
                let v = parse_f64_bytes_fast(field_bytes(c), line_num, "equity_vol")?;
                data.equity_vol_present_count += 1;
                v
            }
            _ => f64::NAN,
        };
        data.equity_vol.push(eqv);

        let r_val = match cols.r {
            Some(c) if !trim_ascii_bytes(field_bytes(c)).is_empty() => {
                parse_f64_bytes_fast(field_bytes(c), line_num, "risk_free_rate")?
            }
            _ => 0.04,
        };
        data.risk_free_rate.push(r_val);

        let d_val = match cols.delta {
            Some(c) if !trim_ascii_bytes(field_bytes(c)).is_empty() => {
                parse_f64_bytes_fast(field_bytes(c), line_num, "payout_yield")?
            }
            _ => 0.0,
        };
        data.payout_yield.push(d_val);

        let t_val = match cols.t {
            Some(c) if !trim_ascii_bytes(field_bytes(c)).is_empty() => {
                parse_f64_bytes_fast(field_bytes(c), line_num, "maturity")?
            }
            _ => 1.0,
        };
        data.maturity.push(t_val);

        if let Some(c) = cols.v {
            data.asset_value.push(parse_f64_bytes_fast(
                field_bytes(c),
                line_num,
                "asset_value",
            )?);
        }
        if let Some(c) = cols.sa {
            data.asset_vol
                .push(parse_f64_bytes_fast(field_bytes(c), line_num, "asset_vol")?);
        }
        if let Some(c) = cols.drift {
            let fb = field_bytes(c);
            let v = if trim_ascii_bytes(fb).is_empty() {
                r_val
            } else {
                parse_f64_bytes_fast(fb, line_num, "asset_drift")?
            };
            data.asset_drift.push(v);
        }
        if let Some(c) = cols.barrier {
            data.barrier
                .push(parse_f64_bytes_fast(field_bytes(c), line_num, "barrier")?);
        } else if let Some(c) = cols.barrier_ratio {
            let ratio = parse_f64_bytes_fast(field_bytes(c), line_num, "barrier_to_face")?;
            data.barrier.push(ratio * f_val);
        }
        if let Some(c) = cols.gamma {
            data.barrier_growth.push(parse_f64_bytes_fast(
                field_bytes(c),
                line_num,
                "barrier_growth",
            )?);
        }
        if let Some(c) = cols.coupon {
            data.coupon
                .push(parse_f64_bytes_fast(field_bytes(c), line_num, "coupon")?);
        }
        if let Some(c) = cols.principal {
            data.principal
                .push(parse_f64_bytes_fast(field_bytes(c), line_num, "principal")?);
        }
        if let Some(c) = cols.tax {
            data.tax_rate
                .push(parse_f64_bytes_fast(field_bytes(c), line_num, "tax_rate")?);
        }
        if let Some(c) = cols.alpha {
            data.bankruptcy_cost.push(parse_f64_bytes_fast(
                field_bytes(c),
                line_num,
                "bankruptcy_cost",
            )?);
        }
        if let Some(c) = cols.ret {
            data.trailing_equity_return.push(parse_f64_bytes_fast(
                field_bytes(c),
                line_num,
                "trailing_equity_return",
            )?);
        }

        row_idx += 1;
    }

    Ok(data)
}

/// Locates the byte offset immediately after the first `b'\n'` at or after `from` (or `file_len` at EOF).
#[cfg(unix)]
fn find_next_line_start(file: &File, from: usize, file_len: usize) -> Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut off = from;
    let mut scratch = [0u8; 4096];
    while off < file_len {
        let to_read = (file_len - off).min(scratch.len());
        let n = file.read_at(&mut scratch[..to_read], off as u64)?;
        if n == 0 {
            break;
        }
        if let Some(pos) = scratch[..n].iter().position(|&b| b == b'\n') {
            return Ok(off + pos + 1);
        }
        off += n;
    }
    Ok(file_len)
}

/// Copies one column across all chunks into `dst` (pre-reserved to `total_rows`).
#[inline]
fn merge_f64_column(
    dst: &mut Vec<f64>,
    chunks: &[FlatPanelData],
    get: impl Fn(&FlatPanelData) -> &[f64],
) {
    let total: usize = chunks.iter().map(|c| get(c).len()).sum();
    if total == 0 {
        return;
    }
    dst.reserve(total);
    for c in chunks {
        let src = get(c);
        if !src.is_empty() {
            dst.extend_from_slice(src);
        }
    }
}

/// Merges parsed chunks into a single contiguous [`FlatPanelData`] in deterministic row order,
/// copying numeric columns concurrently via `std::thread::scope`.
fn merge_panel_chunks(
    chunks: Vec<FlatPanelData>,
    cols: PanelColIndices,
    retain_periods: bool,
) -> FlatPanelData {
    let total_rows: usize = chunks.iter().map(FlatPanelData::len).sum();
    let mut merged = FlatPanelData::default();
    let mut global_firm_map: HashMap<String, usize> = HashMap::new();
    let mut local_to_global: Vec<usize> = Vec::new();
    let mut unnamed_row_counter = 0usize;

    merged.firm_idx.reserve(total_rows);
    if retain_periods {
        merged.periods.reserve(total_rows);
    }

    // Build global firm mapping and copy non-Copy metadata while copying numeric columns in parallel.
    let chunks_ref = &chunks;
    let mut short_term_debt = Vec::new();
    let mut long_term_debt = Vec::new();
    let mut debt_face = Vec::new();
    let mut equity = Vec::new();
    let mut equity_vol = Vec::new();
    let mut risk_free_rate = Vec::new();
    let mut payout_yield = Vec::new();
    let mut maturity = Vec::new();
    let mut asset_value = Vec::new();
    let mut asset_vol = Vec::new();
    let mut asset_drift = Vec::new();
    let mut barrier = Vec::new();
    let mut barrier_growth = Vec::new();
    let mut coupon = Vec::new();
    let mut principal = Vec::new();
    let mut tax_rate = Vec::new();
    let mut bankruptcy_cost = Vec::new();
    let mut trailing_equity_return = Vec::new();

    thread::scope(|scope| {
        scope.spawn(|| merge_f64_column(&mut short_term_debt, chunks_ref, |c| &c.short_term_debt));
        scope.spawn(|| merge_f64_column(&mut long_term_debt, chunks_ref, |c| &c.long_term_debt));
        scope.spawn(|| merge_f64_column(&mut debt_face, chunks_ref, |c| &c.debt_face));
        scope.spawn(|| merge_f64_column(&mut equity, chunks_ref, |c| &c.equity));
        scope.spawn(|| merge_f64_column(&mut equity_vol, chunks_ref, |c| &c.equity_vol));
        scope.spawn(|| merge_f64_column(&mut risk_free_rate, chunks_ref, |c| &c.risk_free_rate));
        scope.spawn(|| merge_f64_column(&mut payout_yield, chunks_ref, |c| &c.payout_yield));
        scope.spawn(|| merge_f64_column(&mut maturity, chunks_ref, |c| &c.maturity));
        if cols.v.is_some() {
            scope.spawn(|| merge_f64_column(&mut asset_value, chunks_ref, |c| &c.asset_value));
        }
        if cols.sa.is_some() {
            scope.spawn(|| merge_f64_column(&mut asset_vol, chunks_ref, |c| &c.asset_vol));
        }
        if cols.drift.is_some() {
            scope.spawn(|| merge_f64_column(&mut asset_drift, chunks_ref, |c| &c.asset_drift));
        }
        if cols.barrier.is_some() || cols.barrier_ratio.is_some() {
            scope.spawn(|| merge_f64_column(&mut barrier, chunks_ref, |c| &c.barrier));
        }
        if cols.gamma.is_some() {
            scope
                .spawn(|| merge_f64_column(&mut barrier_growth, chunks_ref, |c| &c.barrier_growth));
        }
        if cols.coupon.is_some() {
            scope.spawn(|| merge_f64_column(&mut coupon, chunks_ref, |c| &c.coupon));
        }
        if cols.principal.is_some() {
            scope.spawn(|| merge_f64_column(&mut principal, chunks_ref, |c| &c.principal));
        }
        if cols.tax.is_some() {
            scope.spawn(|| merge_f64_column(&mut tax_rate, chunks_ref, |c| &c.tax_rate));
        }
        if cols.alpha.is_some() {
            scope.spawn(|| {
                merge_f64_column(&mut bankruptcy_cost, chunks_ref, |c| &c.bankruptcy_cost)
            });
        }
        if cols.ret.is_some() {
            scope.spawn(|| {
                merge_f64_column(&mut trailing_equity_return, chunks_ref, |c| {
                    &c.trailing_equity_return
                })
            });
        }

        for chunk in chunks_ref {
            merged.equity_vol_present_count += chunk.equity_vol_present_count;
            if cols.firm.is_some() {
                local_to_global.clear();
                local_to_global.reserve(chunk.firm_names.len());
                for nm in &chunk.firm_names {
                    if let Some(&gid) = global_firm_map.get(nm.as_str()) {
                        local_to_global.push(gid);
                    } else {
                        let gid = merged.firm_names.len();
                        merged.firm_names.push(nm.clone());
                        global_firm_map.insert(nm.clone(), gid);
                        local_to_global.push(gid);
                    }
                }
                for &li in &chunk.firm_idx {
                    merged.firm_idx.push(local_to_global[li]);
                }
            } else {
                for _ in 0..chunk.len() {
                    let gid = merged.firm_names.len();
                    merged.firm_names.push(format!("ROW_{unnamed_row_counter}"));
                    merged.firm_idx.push(gid);
                    unnamed_row_counter += 1;
                }
            }
            if retain_periods {
                merged.periods.extend(chunk.periods.iter().cloned());
            }
        }
    });

    merged.short_term_debt = short_term_debt;
    merged.long_term_debt = long_term_debt;
    merged.debt_face = debt_face;
    merged.equity = equity;
    merged.equity_vol = equity_vol;
    merged.risk_free_rate = risk_free_rate;
    merged.payout_yield = payout_yield;
    merged.maturity = maturity;
    merged.asset_value = asset_value;
    merged.asset_vol = asset_vol;
    merged.asset_drift = asset_drift;
    merged.barrier = barrier;
    merged.barrier_growth = barrier_growth;
    merged.coupon = coupon;
    merged.principal = principal;
    merged.tax_rate = tax_rate;
    merged.bankruptcy_cost = bankruptcy_cost;
    merged.trailing_equity_return = trailing_equity_return;
    merged
}

/// Resolves column indices from a parsed CSV header vector.
fn resolve_panel_col_indices(headers: &[String]) -> Result<PanelColIndices> {
    let n_cols = headers.len();
    let mut col_map: HashMap<&str, usize> = HashMap::with_capacity(n_cols);
    for (i, h) in headers.iter().enumerate() {
        col_map.insert(h.as_str(), i);
    }

    let find_any = |names: &[&str]| -> Option<usize> {
        for &nm in names {
            if let Some(&idx) = col_map.get(nm) {
                return Some(idx);
            }
        }
        None
    };

    let cols = PanelColIndices {
        n_cols,
        firm: find_any(&["firm_id", "firm", "cik", "ticker", "id"]),
        period: find_any(&["period", "date", "month", "year"]),
        equity: find_any(&["equity", "equity_value", "market_cap", "E"]),
        eq_vol: find_any(&["equity_vol", "sigma_e", "sigma_E"]),
        debt_face: find_any(&["debt_face", "default_point", "debt", "F"]),
        std_debt: find_any(&["short_term_debt", "std", "dlc"]),
        ltd_debt: find_any(&["long_term_debt", "ltd", "dltt"]),
        r: find_any(&["risk_free_rate", "r", "rf"]),
        delta: find_any(&["payout_yield", "delta", "dividend_yield"]),
        t: find_any(&["maturity", "horizon", "T"]),
        v: find_any(&["asset_value", "V"]),
        sa: find_any(&["asset_vol", "sigma_a", "sigma_A"]),
        drift: find_any(&["asset_drift", "mu_a", "mu_A", "mu"]),
        barrier: find_any(&["barrier", "K"]),
        barrier_ratio: find_any(&["barrier_to_face", "barrier_ratio"]),
        gamma: find_any(&["barrier_growth", "gamma"]),
        coupon: find_any(&["coupon", "C"]),
        principal: find_any(&["principal", "P"]),
        tax: find_any(&["tax_rate", "tau"]),
        alpha: find_any(&["bankruptcy_cost", "alpha"]),
        ret: find_any(&["trailing_equity_return", "equity_return"]),
    };

    if cols.debt_face.is_none() && (cols.std_debt.is_none() || cols.ltd_debt.is_none()) {
        return Err(MertonError::CsvParse {
            line: 1,
            message:
                "CSV must contain either `debt_face` or both `short_term_debt` and `long_term_debt`"
                    .to_string(),
        });
    }
    if cols.equity.is_none() && cols.v.is_none() {
        return Err(MertonError::CsvParse {
            line: 1,
            message: "CSV must contain either `equity` or `asset_value`".to_string(),
        });
    }
    Ok(cols)
}

/// Parses the CSV header from the front of `raw`, returning `(headers, header_end_byte, header_line_num)`.
fn parse_header_prefix(raw: &[u8]) -> Result<(Vec<String>, usize, usize)> {
    let mut pos = 0usize;
    let mut header_line_num = 0usize;
    loop {
        if pos >= raw.len() {
            return Err(MertonError::CsvParse {
                line: 1,
                message: "CSV input contains no header row".to_string(),
            });
        }
        let rel_nl = raw[pos..].iter().position(|&b| b == b'\n');
        let line_end = rel_nl.map_or(raw.len(), |off| pos + off);
        let line_bytes = raw[pos..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&raw[pos..line_end]);
        pos = rel_nl.map_or(raw.len(), |_| line_end + 1);
        header_line_num += 1;
        let line_bytes = if header_line_num == 1 {
            line_bytes
                .strip_prefix(&[0xEF, 0xBB, 0xBF])
                .unwrap_or(line_bytes)
        } else {
            line_bytes
        };
        if trim_ascii_bytes(line_bytes).is_empty() {
            continue;
        }
        let text = std::str::from_utf8(line_bytes).map_err(|_| MertonError::CsvParse {
            line: header_line_num,
            message: "invalid UTF-8 in CSV header".to_string(),
        })?;
        let parsed = parse_csv_line(text, header_line_num, ',')?;
        if parsed.is_empty() {
            return Err(MertonError::CsvParse {
                line: header_line_num,
                message: "empty CSV header".to_string(),
            });
        }
        let headers = parsed.into_iter().map(|s| s.trim().to_string()).collect();
        return Ok((headers, pos, header_line_num));
    }
}

/// Reads a CSV structural credit panel directly into contiguous [`FlatPanelData`] buffers.
///
/// Uses a bit-exact Clinger fast-path decimal parser, parallel `pread` chunk reading on Unix
/// (avoiding a monolithic single-threaded `fs::read`), newline-aligned `std::thread::scope`
/// parsing, and parallel column merging with deterministic firm interning.
pub fn read_firm_month_panel_fast(
    path: &Path,
    ltd_weight: f64,
    retain_periods: bool,
) -> Result<FlatPanelData> {
    require_non_negative("ltd_weight", ltd_weight)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let file = File::open(path)?;
        let file_len = file.metadata()?.len() as usize;
        if file_len >= 256 * 1024 {
            // Read header prefix (first line usually < 256 bytes; expand only if needed).
            let mut prefix_len = file_len.min(8192);
            let (headers, header_end, header_line_num) = loop {
                let mut prefix = vec![0u8; prefix_len];
                file.read_exact_at(&mut prefix, 0)?;
                if prefix_len == file_len || prefix.contains(&b'\n') {
                    // Ensure we actually captured a non-empty header line ending in '\n'.
                    let has_header_nl = prefix.split(|&b| b == b'\n').any(|ln| {
                        !trim_ascii_bytes(ln.strip_suffix(b"\r").unwrap_or(ln)).is_empty()
                    });
                    if has_header_nl && (prefix_len == file_len || prefix.contains(&b'\n')) {
                        match parse_header_prefix(&prefix) {
                            Ok((h, end, ln)) if end < prefix_len || prefix_len == file_len => {
                                break (h, end, ln);
                            }
                            Ok(_) if prefix_len < file_len => {
                                prefix_len = (prefix_len * 2).min(file_len);
                                continue;
                            }
                            Err(e) => return Err(e),
                            Ok(v) => break v,
                        }
                    }
                }
                prefix_len = (prefix_len * 2).min(file_len);
            };
            let cols = resolve_panel_col_indices(&headers)?;
            let body_len = file_len.saturating_sub(header_end);
            if body_len == 0 {
                return Ok(FlatPanelData::default());
            }

            let workers = resolve_thread_count(0, body_len / (64 * 1024));
            let mut bounds = Vec::with_capacity(workers + 1);
            bounds.push(header_end);
            for i in 1..workers {
                let approx = header_end + (body_len * i) / workers;
                let b = find_next_line_start(&file, approx, file_len)?;
                if b > *bounds.last().unwrap_or(&header_end) {
                    bounds.push(b);
                }
            }
            if *bounds.last().unwrap_or(&header_end) < file_len {
                bounds.push(file_len);
            }

            let n_ranges = bounds.len().saturating_sub(1);
            let file_ref = &file;
            let bounds_ref = &bounds;
            let chunk_results: Vec<Result<FlatPanelData>> = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(n_ranges);
                for idx in 0..n_ranges {
                    let start = bounds_ref[idx];
                    let end = bounds_ref[idx + 1];
                    let sz = end - start;
                    handles.push(scope.spawn(move || -> Result<FlatPanelData> {
                        let mut buf = vec![0u8; sz];
                        file_ref.read_exact_at(&mut buf, start as u64)?;
                        parse_panel_chunk(
                            &buf,
                            header_line_num + idx,
                            idx,
                            cols,
                            ltd_weight,
                            retain_periods,
                        )
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    match h.join() {
                        Ok(r) => out.push(r),
                        Err(_) => out.push(Err(MertonError::Io {
                            message: "worker panicked in io::read_firm_month_panel_fast"
                                .to_string(),
                        })),
                    }
                }
                out
            });

            let mut chunks = Vec::with_capacity(chunk_results.len());
            for res in chunk_results {
                chunks.push(res?);
            }
            return Ok(merge_panel_chunks(chunks, cols, retain_periods));
        }
    }

    let raw = fs::read(path)?;
    let (headers, pos, header_line_num) = parse_header_prefix(&raw)?;
    let cols = resolve_panel_col_indices(&headers)?;
    let body = &raw[pos..];
    if body.is_empty() {
        return Ok(FlatPanelData::default());
    }

    let workers = if body.len() >= 256 * 1024 {
        resolve_thread_count(0, body.len() / (64 * 1024))
    } else {
        1
    };

    if workers == 1 {
        return parse_panel_chunk(body, header_line_num, 0, cols, ltd_weight, retain_periods);
    }

    // Partition body at exact newline boundaries (non-Unix fallback).
    let mut slices: Vec<&[u8]> = Vec::with_capacity(workers);
    let mut start = 0usize;
    let target_step = body.len().div_ceil(workers);
    for w in 0..workers {
        if start >= body.len() {
            break;
        }
        if w + 1 == workers {
            slices.push(&body[start..]);
            break;
        }
        let approx = (start + target_step).min(body.len());
        let end = body[approx..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(body.len(), |off| approx + off + 1);
        slices.push(&body[start..end]);
        start = end;
    }

    let chunk_results: Vec<Result<FlatPanelData>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(slices.len());
        for (idx, slice) in slices.into_iter().enumerate() {
            handles.push(scope.spawn(move || {
                parse_panel_chunk(
                    slice,
                    header_line_num + idx,
                    idx,
                    cols,
                    ltd_weight,
                    retain_periods,
                )
            }));
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(r) => out.push(r),
                Err(_) => out.push(Err(MertonError::Io {
                    message: "worker panicked in io::read_firm_month_panel_fast".to_string(),
                })),
            }
        }
        out
    });

    let mut chunks = Vec::with_capacity(chunk_results.len());
    for res in chunk_results {
        chunks.push(res?);
    }
    Ok(merge_panel_chunks(chunks, cols, retain_periods))
}

/// Parses CBOE VIX closing volatility records (`cboe_vix_real.csv`) from a [`CsvTable`].
pub fn parse_vix(table: &CsvTable) -> Result<Vec<VixRecord>> {
    let cols = table.header_index();
    let idx_date = require_col(&cols, "date")?;
    let idx_close = require_col(&cols, "close")?;

    let mut out = Vec::with_capacity(table.rows.len());
    for (i, row) in table.rows.iter().enumerate() {
        let line = i + 2;
        if row[idx_close].trim().is_empty() {
            continue;
        }
        out.push(VixRecord {
            date: row[idx_date].trim().to_string(),
            close: parse_f64_cell(&row[idx_close], line, "close")?,
        });
    }
    Ok(out)
}
