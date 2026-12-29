//! Zero-dependency CSV and structured JSON I/O utilities for empirical panels and outputs.
//!
//! Supports RFC-4180 CSV reading/writing, minimal zero-dependency JSON serialization,
//! and typed record schemas matching firm-month credit panels as well as public empirical
//! datasets (SEC EDGAR `corporate_debt_at_risk`, UST yield curve, CBOE VIX, FDIC Call Reports).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{require_non_negative, MertonError, Result};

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

/// Records `(start, end)` byte spans of comma-separated fields in an unquoted line without allocations.
#[inline]
fn split_unquoted_spans(line: &str, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let bytes = line.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b',' {
            out.push((start, i));
            start = i + 1;
        }
    }
    out.push((start, bytes.len()));
}

/// Reads a CSV structural credit panel directly into contiguous [`FlatPanelData`] buffers
/// using a reusable line buffer (zero per-cell heap allocations on standard unquoted CSV rows).
pub fn read_firm_month_panel_fast(
    path: &Path,
    ltd_weight: f64,
    retain_periods: bool,
) -> Result<FlatPanelData> {
    require_non_negative("ltd_weight", ltd_weight)?;
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = String::with_capacity(256);

    // Read header line (skipping leading blank lines)
    let mut line_num = 0usize;
    let headers: Vec<String> = loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            return Err(MertonError::CsvParse {
                line: 1,
                message: "CSV input contains no header row".to_string(),
            });
        }
        line_num += 1;
        let trimmed = line_buf
            .trim_end_matches(&['\r', '\n'][..])
            .trim_start_matches('\u{feff}');
        if trimmed.trim().is_empty() {
            continue;
        }
        let parsed = parse_csv_line(trimmed, line_num, ',')?;
        if parsed.is_empty() {
            return Err(MertonError::CsvParse {
                line: line_num,
                message: "empty CSV header".to_string(),
            });
        }
        break parsed.into_iter().map(|s| s.trim().to_string()).collect();
    };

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

    let idx_firm = find_any(&["firm_id", "firm", "cik", "ticker", "id"]);
    let idx_period = find_any(&["period", "date", "month", "year"]);
    let idx_equity = find_any(&["equity", "equity_value", "market_cap", "E"]);
    let idx_eq_vol = find_any(&["equity_vol", "sigma_e", "sigma_E"]);
    let idx_debt_face = find_any(&["debt_face", "default_point", "debt", "F"]);
    let idx_std = find_any(&["short_term_debt", "std", "dlc"]);
    let idx_ltd = find_any(&["long_term_debt", "ltd", "dltt"]);
    let idx_r = find_any(&["risk_free_rate", "r", "rf"]);
    let idx_delta = find_any(&["payout_yield", "delta", "dividend_yield"]);
    let idx_t = find_any(&["maturity", "horizon", "T"]);
    let idx_v = find_any(&["asset_value", "V"]);
    let idx_sa = find_any(&["asset_vol", "sigma_a", "sigma_A"]);
    let idx_drift = find_any(&["asset_drift", "mu_a", "mu_A", "mu"]);
    let idx_barrier = find_any(&["barrier", "K"]);
    let idx_barrier_ratio = find_any(&["barrier_to_face", "barrier_ratio"]);
    let idx_gamma = find_any(&["barrier_growth", "gamma"]);
    let idx_coupon = find_any(&["coupon", "C"]);
    let idx_principal = find_any(&["principal", "P"]);
    let idx_tax = find_any(&["tax_rate", "tau"]);
    let idx_alpha = find_any(&["bankruptcy_cost", "alpha"]);
    let idx_ret = find_any(&["trailing_equity_return", "equity_return"]);

    if idx_debt_face.is_none() && (idx_std.is_none() || idx_ltd.is_none()) {
        return Err(MertonError::CsvParse {
            line: 1,
            message:
                "CSV must contain either `debt_face` or both `short_term_debt` and `long_term_debt`"
                    .to_string(),
        });
    }
    if idx_equity.is_none() && idx_v.is_none() {
        return Err(MertonError::CsvParse {
            line: 1,
            message: "CSV must contain either `equity` or `asset_value`".to_string(),
        });
    }

    let mut data = FlatPanelData::default();
    let mut firm_lookup: HashMap<String, usize> = HashMap::new();
    let mut last_firm_name = String::new();
    let mut last_firm_id = 0usize;
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(n_cols);
    let mut owned_fields: Vec<String> = Vec::new();
    let mut row_idx = 0usize;

    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            break;
        }
        line_num += 1;
        let trimmed = line_buf.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.trim().is_empty() {
            continue;
        }

        let is_quoted = trimmed.as_bytes().contains(&b'"');
        let field_count = if is_quoted {
            owned_fields = parse_csv_line(trimmed, line_num, ',')?;
            owned_fields.len()
        } else {
            split_unquoted_spans(trimmed, &mut spans);
            spans.len()
        };

        if field_count != n_cols {
            return Err(MertonError::CsvParse {
                line: line_num,
                message: format!("expected {n_cols} columns, got {field_count}"),
            });
        }

        let field_at = |col: usize| -> &str {
            if is_quoted {
                owned_fields[col].as_str()
            } else {
                let (a, b) = spans[col];
                &trimmed[a..b]
            }
        };

        // Intern firm_id with single-entry cache (ideal for firm-sorted panels).
        let f_idx = if let Some(c) = idx_firm {
            let name = field_at(c).trim();
            if !last_firm_name.is_empty() && name == last_firm_name {
                last_firm_id
            } else if let Some(&id) = firm_lookup.get(name) {
                last_firm_name.clear();
                last_firm_name.push_str(name);
                last_firm_id = id;
                id
            } else {
                let id = data.firm_names.len();
                let owned = name.to_string();
                data.firm_names.push(owned.clone());
                firm_lookup.insert(owned.clone(), id);
                last_firm_name = owned;
                last_firm_id = id;
                id
            }
        } else {
            let id = data.firm_names.len();
            data.firm_names.push(format!("ROW_{row_idx}"));
            id
        };
        data.firm_idx.push(f_idx);

        if retain_periods {
            if let Some(c) = idx_period {
                data.periods.push(field_at(c).trim().to_string());
            } else {
                data.periods.push(row_idx.to_string());
            }
        }

        let (std_val, ltd_val, f_val) = if let Some(c) = idx_debt_face {
            let f = parse_f64_cell(field_at(c), line_num, "debt_face")?;
            let s = match idx_std {
                Some(sc) if !field_at(sc).trim().is_empty() => {
                    parse_f64_cell(field_at(sc), line_num, "short_term_debt")?
                }
                _ => f,
            };
            let l = match idx_ltd {
                Some(lc) if !field_at(lc).trim().is_empty() => {
                    parse_f64_cell(field_at(lc), line_num, "long_term_debt")?
                }
                _ => 0.0,
            };
            (s, l, f)
        } else {
            let sc = idx_std.unwrap_or(0);
            let lc = idx_ltd.unwrap_or(0);
            let s = parse_f64_cell(field_at(sc), line_num, "short_term_debt")?;
            let l = parse_f64_cell(field_at(lc), line_num, "long_term_debt")?;
            (s, l, s + ltd_weight * l)
        };
        data.short_term_debt.push(std_val);
        data.long_term_debt.push(ltd_val);
        data.debt_face.push(f_val);

        if let Some(c) = idx_equity {
            data.equity
                .push(parse_f64_cell(field_at(c), line_num, "equity")?);
        }

        let eqv = match idx_eq_vol {
            Some(c) if !field_at(c).trim().is_empty() => {
                let v = parse_f64_cell(field_at(c), line_num, "equity_vol")?;
                data.equity_vol_present_count += 1;
                v
            }
            _ => f64::NAN,
        };
        data.equity_vol.push(eqv);

        let r_val = match idx_r {
            Some(c) if !field_at(c).trim().is_empty() => {
                parse_f64_cell(field_at(c), line_num, "risk_free_rate")?
            }
            _ => 0.04,
        };
        data.risk_free_rate.push(r_val);

        let d_val = match idx_delta {
            Some(c) if !field_at(c).trim().is_empty() => {
                parse_f64_cell(field_at(c), line_num, "payout_yield")?
            }
            _ => 0.0,
        };
        data.payout_yield.push(d_val);

        let t_val = match idx_t {
            Some(c) if !field_at(c).trim().is_empty() => {
                parse_f64_cell(field_at(c), line_num, "maturity")?
            }
            _ => 1.0,
        };
        data.maturity.push(t_val);

        if let Some(c) = idx_v {
            data.asset_value
                .push(parse_f64_cell(field_at(c), line_num, "asset_value")?);
        }
        if let Some(c) = idx_sa {
            data.asset_vol
                .push(parse_f64_cell(field_at(c), line_num, "asset_vol")?);
        }
        if let Some(c) = idx_drift {
            let v = if field_at(c).trim().is_empty() {
                r_val
            } else {
                parse_f64_cell(field_at(c), line_num, "asset_drift")?
            };
            data.asset_drift.push(v);
        }
        if let Some(c) = idx_barrier {
            data.barrier
                .push(parse_f64_cell(field_at(c), line_num, "barrier")?);
        } else if let Some(c) = idx_barrier_ratio {
            let ratio = parse_f64_cell(field_at(c), line_num, "barrier_to_face")?;
            data.barrier.push(ratio * f_val);
        }
        if let Some(c) = idx_gamma {
            data.barrier_growth
                .push(parse_f64_cell(field_at(c), line_num, "barrier_growth")?);
        }
        if let Some(c) = idx_coupon {
            data.coupon
                .push(parse_f64_cell(field_at(c), line_num, "coupon")?);
        }
        if let Some(c) = idx_principal {
            data.principal
                .push(parse_f64_cell(field_at(c), line_num, "principal")?);
        }
        if let Some(c) = idx_tax {
            data.tax_rate
                .push(parse_f64_cell(field_at(c), line_num, "tax_rate")?);
        }
        if let Some(c) = idx_alpha {
            data.bankruptcy_cost
                .push(parse_f64_cell(field_at(c), line_num, "bankruptcy_cost")?);
        }
        if let Some(c) = idx_ret {
            data.trailing_equity_return.push(parse_f64_cell(
                field_at(c),
                line_num,
                "trailing_equity_return",
            )?);
        }

        row_idx += 1;
    }

    Ok(data)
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
