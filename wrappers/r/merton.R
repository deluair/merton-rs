# Zero-dependency R wrapper for the pure-Rust `merton` (`merton-cli`) engine.
#
# Marshals R data.frames / data.tables via `data.table::fwrite` (with a base-R
# `utils::write.csv` fallback if `data.table` is absent), invokes the compiled
# Rust binary directly, and parses structured JSON results using `jsonlite` when
# available or a built-in zero-dependency base-R RFC-8259 parser otherwise.
#
# Usage:
#   source("wrappers/r/merton.R")
#   df  <- data.table::fread("benchmarks/data/parity.csv")
#   est <- merton_estimate(df, mode = "full", threads = 8L)
#   pan <- merton_panel(df, threads = 8L)
#   sol <- merton_solve(equity = 62.5, eq_vol = 0.48, debt = 100.0, rate = 0.045)

# ---------------------------------------------------------------------------
# Binary Discovery & Process Execution
# ---------------------------------------------------------------------------

.merton_wrapper_dir <- local({
  ofile <- NULL
  for (i in rev(seq_len(sys.nframe()))) {
    f <- sys.frame(i)
    if (!is.null(f$ofile)) {
      ofile <- f$ofile
      break
    }
  }
  if (is.null(ofile)) {
    args <- commandArgs(trailingOnly = FALSE)
    hit <- grep("^--file=", args, value = TRUE)
    if (length(hit) > 0L) ofile <- sub("^--file=", "", hit[1L])
  }
  if (!is.null(ofile) && nzchar(ofile)) {
    dirname(normalizePath(ofile, winslash = "/", mustWork = FALSE))
  } else {
    NULL
  }
})

merton_find_bin <- function(binary = NULL) {
  exe_suffix <- if (.Platform$OS.type == "windows") ".exe" else ""
  bin_names <- paste0(c("merton", "merton-cli"), exe_suffix)

  resolve_one <- function(p) {
    if (is.null(p) || !nzchar(p)) return(NULL)
    if (file.exists(p) && !dir.exists(p)) {
      return(normalizePath(p, winslash = "/", mustWork = TRUE))
    }
    w <- unname(Sys.which(p))
    if (nzchar(w)) return(normalizePath(w, winslash = "/", mustWork = TRUE))
    NULL
  }

  if (!is.null(binary)) {
    hit <- resolve_one(binary)
    if (!is.null(hit)) return(hit)
    stop(sprintf("Specified merton binary not found: %s", binary), call. = FALSE)
  }

  for (env_var in c("MERTON_BIN", "MERTON_CLI")) {
    hit <- resolve_one(Sys.getenv(env_var, unset = ""))
    if (!is.null(hit)) return(hit)
  }

  candidates <- character(0)
  cargo_dir <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_dir)) {
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(cargo_dir, prof, nm))
      }
    }
  }

  search_bases <- c(".", "..", file.path("..", ".."))
  if (!is.null(.merton_wrapper_dir)) {
    search_bases <- c(file.path(.merton_wrapper_dir, "..", ".."), search_bases)
  }
  for (base in search_bases) {
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(base, "target", prof, nm))
      }
    }
  }

  for (cand in candidates) {
    if (file.exists(cand) && !dir.exists(cand)) {
      return(normalizePath(cand, winslash = "/", mustWork = TRUE))
    }
  }

  for (nm in bin_names) {
    hit <- resolve_one(nm)
    if (!is.null(hit)) return(hit)
  }

  stop(
    "Could not locate compiled `merton` binary. Run `cargo build --release` ",
    "in merton-rs, add `merton` to PATH, or set MERTON_BIN.",
    call. = FALSE
  )
}

.merton_quote_args <- function(args) {
  if (.Platform$OS.type == "windows") {
    vapply(
      args,
      function(a) if (grepl("[[:space:]]", a)) shQuote(a, type = "cmd") else a,
      character(1),
      USE.NAMES = FALSE
    )
  } else {
    args
  }
}

.merton_run_cli <- function(args, binary = NULL) {
  bin <- merton_find_bin(binary)
  out_file <- tempfile("merton_out_", fileext = ".json")
  err_file <- tempfile("merton_err_", fileext = ".log")
  on.exit(unlink(c(out_file, err_file), force = TRUE), add = TRUE)

  status <- system2(
    command = bin,
    args = .merton_quote_args(args),
    stdout = out_file,
    stderr = err_file
  )
  if (!identical(as.integer(status), 0L)) {
    err_txt <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
    out_txt <- if (file.exists(out_file)) paste(readLines(out_file, warn = FALSE), collapse = "\n") else ""
    msg <- if (nzchar(err_txt)) err_txt else if (nzchar(out_txt)) out_txt else sprintf("exit status %s", status)
    stop(sprintf("merton CLI failed (%s): %s", paste(args[seq_len(min(2L, length(args)))], collapse = " "), msg), call. = FALSE)
  }
  paste(readLines(out_file, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
}

.merton_write_csv <- function(data, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(data, file = path, na = "", quote = "auto", showProgress = FALSE)
  } else {
    utils::write.csv(data, file = path, row.names = FALSE, na = "")
  }
}

.merton_prepare_csv <- function(data) {
  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV file not found: %s", data), call. = FALSE)
    }
    return(list(path = normalizePath(data, winslash = "/", mustWork = TRUE), is_temp = FALSE))
  }
  if (!is.data.frame(data)) {
    stop("`data` must be a data.frame, data.table, or path to a CSV file.", call. = FALSE)
  }
  if (nrow(data) == 0L) {
    stop("`data` contains zero rows.", call. = FALSE)
  }
  tmp_csv <- tempfile("merton_in_", fileext = ".csv")
  .merton_write_csv(data, tmp_csv)
  list(path = tmp_csv, is_temp = TRUE)
}

# ---------------------------------------------------------------------------
# Zero-Dependency Base-R JSON Parser (used when jsonlite is not installed)
# ---------------------------------------------------------------------------

.merton_records_to_df <- function(records) {
  if (length(records) == 0L) {
    return(data.frame(stringsAsFactors = FALSE))
  }
  if (is.data.frame(records)) {
    return(as.data.frame(records, stringsAsFactors = FALSE))
  }
  all_keys <- character(0)
  for (rec in records) {
    ks <- names(rec)
    if (!is.null(ks)) {
      new_k <- setdiff(ks, all_keys)
      if (length(new_k) > 0L) all_keys <- c(all_keys, new_k)
    }
  }
  if (length(all_keys) == 0L) {
    return(data.frame(stringsAsFactors = FALSE))
  }
  n <- length(records)
  cols <- vector("list", length(all_keys))
  names(cols) <- all_keys
  for (k in all_keys) {
    vals <- lapply(records, function(rec) {
      if (k %in% names(rec)) rec[[k]] else NULL
    })
    non_null <- Filter(Negate(is.null), vals)
    if (length(non_null) == 0L) {
      cols[[k]] <- rep(NA_real_, n)
    } else if (all(vapply(non_null, is.logical, logical(1)))) {
      cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA else as.logical(v), logical(1))
    } else if (all(vapply(non_null, is.numeric, logical(1)))) {
      cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1))
    } else {
      cols[[k]] <- vapply(vals, function(v) if (is.null(v)) NA_character_ else as.character(v), character(1))
    }
  }
  as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
}

.merton_parse_json_base <- function(text) {
  st <- new.env(parent = emptyenv())
  st$bytes <- charToRaw(enc2utf8(text))
  st$n <- length(st$bytes)
  st$pos <- 1L

  is_ws <- rep(FALSE, 256L)
  is_ws[c(9L, 10L, 13L, 32L) + 1L] <- TRUE
  is_num <- rep(FALSE, 256L)
  is_num[as.integer(charToRaw("0123456789eE.+-")) + 1L] <- TRUE

  b_quote <- as.raw(34L)
  b_bs    <- as.raw(92L)
  b_lbrc  <- as.raw(123L)
  b_rbrc  <- as.raw(125L)
  b_lbrk  <- as.raw(91L)
  b_rbrk  <- as.raw(93L)
  b_colon <- as.raw(58L)
  b_comma <- as.raw(44L)

  skip_ws <- function() {
    while (st$pos <= st$n && is_ws[as.integer(st$bytes[st$pos]) + 1L]) {
      st$pos <- st$pos + 1L
    }
  }

  parse_string <- function() {
    st$pos <- st$pos + 1L # skip opening quote
    out <- character(0)
    seg_start <- st$pos
    while (st$pos <= st$n) {
      b <- st$bytes[st$pos]
      if (b == b_quote) {
        if (st$pos > seg_start) {
          out <- c(out, rawToChar(st$bytes[seg_start:(st$pos - 1L)]))
        }
        st$pos <- st$pos + 1L
        return(paste(out, collapse = ""))
      }
      if (b == b_bs) {
        if (st$pos > seg_start) {
          out <- c(out, rawToChar(st$bytes[seg_start:(st$pos - 1L)]))
        }
        st$pos <- st$pos + 1L
        esc <- rawToChar(st$bytes[st$pos])
        if (esc == "u") {
          hex <- rawToChar(st$bytes[(st$pos + 1L):(st$pos + 4L)])
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
          st$pos <- st$pos + 5L
        } else {
          mapped <- switch(
            esc,
            "\"" = "\"",
            "\\" = "\\",
            "/"  = "/",
            "b"  = "\b",
            "f"  = "\f",
            "n"  = "\n",
            "r"  = "\r",
            "t"  = "\t",
            esc
          )
          out <- c(out, mapped)
          st$pos <- st$pos + 1L
        }
        seg_start <- st$pos
      } else {
        st$pos <- st$pos + 1L
      }
    }
    stop("Malformed JSON: unterminated string", call. = FALSE)
  }

  parse_value <- NULL

  parse_object <- function() {
    st$pos <- st$pos + 1L # skip '{'
    skip_ws()
    res <- list()
    if (st$pos <= st$n && st$bytes[st$pos] == b_rbrc) {
      st$pos <- st$pos + 1L
      return(res)
    }
    keys <- character(0)
    vals <- list()
    idx <- 0L
    repeat {
      skip_ws()
      k <- parse_string()
      skip_ws()
      if (st$pos > st$n || st$bytes[st$pos] != b_colon) {
        stop("Malformed JSON: expected ':'", call. = FALSE)
      }
      st$pos <- st$pos + 1L
      skip_ws()
      v <- parse_value()
      idx <- idx + 1L
      keys[idx] <- k
      vals[idx] <- list(v)
      skip_ws()
      if (st$pos <= st$n && st$bytes[st$pos] == b_comma) {
        st$pos <- st$pos + 1L
      } else if (st$pos <= st$n && st$bytes[st$pos] == b_rbrc) {
        st$pos <- st$pos + 1L
        break
      } else {
        stop("Malformed JSON: expected ',' or '}'", call. = FALSE)
      }
    }
    names(vals) <- keys
    vals
  }

  parse_array <- function() {
    st$pos <- st$pos + 1L # skip '['
    skip_ws()
    items <- list()
    if (st$pos <= st$n && st$bytes[st$pos] == b_rbrk) {
      st$pos <- st$pos + 1L
      return(items)
    }
    idx <- 0L
    repeat {
      skip_ws()
      idx <- idx + 1L
      items[idx] <- list(parse_value())
      skip_ws()
      if (st$pos <= st$n && st$bytes[st$pos] == b_comma) {
        st$pos <- st$pos + 1L
      } else if (st$pos <= st$n && st$bytes[st$pos] == b_rbrk) {
        st$pos <- st$pos + 1L
        break
      } else {
        stop("Malformed JSON: expected ',' or ']'", call. = FALSE)
      }
    }
    if (length(items) > 0L) {
      is_obj <- all(vapply(items, function(x) is.list(x) && !is.null(names(x)), logical(1)))
      if (is_obj) return(.merton_records_to_df(items))
      if (all(vapply(items, function(x) is.numeric(x) && length(x) == 1L, logical(1)))) {
        return(vapply(items, as.numeric, numeric(1)))
      }
      if (all(vapply(items, function(x) is.character(x) && length(x) == 1L, logical(1)))) {
        return(vapply(items, as.character, character(1)))
      }
    }
    items
  }

  parse_value <- function() {
    skip_ws()
    if (st$pos > st$n) {
      stop("Malformed JSON: unexpected end of input", call. = FALSE)
    }
    b <- st$bytes[st$pos]
    if (b == b_lbrc) return(parse_object())
    if (b == b_lbrk) return(parse_array())
    if (b == b_quote) return(parse_string())
    ch <- rawToChar(b)
    if (ch == "t") {
      st$pos <- st$pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      st$pos <- st$pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      st$pos <- st$pos + 4L
      return(NULL)
    }
    start <- st$pos
    while (st$pos <= st$n && is_num[as.integer(st$bytes[st$pos]) + 1L]) {
      st$pos <- st$pos + 1L
    }
    as.numeric(rawToChar(st$bytes[start:(st$pos - 1L)]))
  }

  parse_value()
}

.merton_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(text, simplifyVector = TRUE, simplifyDataFrame = TRUE))
  }
  .merton_parse_json_base(text)
}

.merton_list_to_row_df <- function(x) {
  if (length(x) == 0L) {
    return(data.frame(stringsAsFactors = FALSE))
  }
  clean <- lapply(x, function(v) if (is.null(v)) NA_real_ else v)
  as.data.frame(clean, stringsAsFactors = FALSE, check.names = FALSE)
}

# ---------------------------------------------------------------------------
# Public R Wrapper Functions
# ---------------------------------------------------------------------------

#' Estimate Structural Credit Risk Models on a Firm-Month Panel
#'
#' Marshals `data` via `data.table::fwrite` (or accepts a CSV path directly),
#' invokes the compiled Rust `merton` CLI, and returns a tidy S3 list of
#' summary estimates (`data.frame`), sample rows (`data.frame`), and optional
#' stress-sweep / EDGAR annual cohort tables (`data.frame`).
merton_estimate <- function(
  data,
  mode = "auto",
  threads = 0L,
  window = 12L,
  ppy = 12.0,
  horizon = 1.0,
  ltd_weight = 0.5,
  binary = NULL
) {
  src <- .merton_prepare_csv(data)
  out_json <- tempfile("merton_est_", fileext = ".json")
  on.exit({
    if (src$is_temp) unlink(src$path, force = TRUE)
    unlink(out_json, force = TRUE)
  }, add = TRUE)

  .merton_run_cli(
    c(
      "estimate",
      "--input", src$path,
      "--mode", as.character(mode),
      "--threads", as.character(as.integer(threads)),
      "--window", as.character(as.integer(window)),
      "--ppy", sprintf("%.17g", as.numeric(ppy)),
      "--horizon", sprintf("%.17g", as.numeric(horizon)),
      "--ltd-weight", sprintf("%.17g", as.numeric(ltd_weight)),
      "--output", out_json
    ),
    binary = binary
  )

  raw_txt <- paste(readLines(out_json, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  parsed <- .merton_parse_json(raw_txt)

  res <- list(
    command        = parsed$command,
    mode           = parsed$mode,
    n_rows         = as.integer(parsed$n_rows),
    n_firms        = if (!is.null(parsed$n_firms)) as.integer(parsed$n_firms) else NA_integer_,
    n_estimated    = if (!is.null(parsed$n_estimated)) as.integer(parsed$n_estimated) else as.integer(parsed$n_rows),
    threads        = as.integer(parsed$threads),
    io_ms          = as.numeric(parsed$io_ms),
    compute_ms     = as.numeric(parsed$compute_ms),
    elapsed_ms     = as.numeric(parsed$elapsed_ms),
    estimates      = .merton_list_to_row_df(parsed$estimates),
    sample_rows    = if (!is.null(parsed$sample_rows)) .merton_records_to_df(parsed$sample_rows) else NULL,
    stress_summary = if (!is.null(parsed$stress_summary)) .merton_records_to_df(parsed$stress_summary) else NULL,
    annual_cohorts = if (!is.null(parsed$annual_cohorts)) .merton_records_to_df(parsed$annual_cohorts) else NULL
  )
  class(res) <- c("merton_estimate", "list")
  res
}

#' Full Per-Row Multi-Model Panel Estimation via `merton parity`
#'
#' Returns a tidy R list with `$summary` (1-row data.frame), `$rows` (N-row
#' data.frame across Merton 1974, Greeks, Bharath-Shumway Naive DD, Black-Cox
#' 1976, Leland 1994, and Leland-Toft 1996), and optional `$kmv_rows`.
merton_panel <- function(
  data,
  threads = 0L,
  window = 12L,
  ppy = 12.0,
  ltd_weight = 0.5,
  binary = NULL
) {
  src <- .merton_prepare_csv(data)
  out_json <- tempfile("merton_panel_", fileext = ".json")
  on.exit({
    if (src$is_temp) unlink(src$path, force = TRUE)
    unlink(out_json, force = TRUE)
  }, add = TRUE)

  .merton_run_cli(
    c(
      "parity",
      "--input", src$path,
      "--threads", as.character(as.integer(threads)),
      "--window", as.character(as.integer(window)),
      "--ppy", sprintf("%.17g", as.numeric(ppy)),
      "--ltd-weight", sprintf("%.17g", as.numeric(ltd_weight)),
      "--output", out_json
    ),
    binary = binary
  )

  raw_txt <- paste(readLines(out_json, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  parsed <- .merton_parse_json(raw_txt)

  res <- list(
    command    = parsed$command,
    n_rows     = as.integer(parsed$n_rows),
    threads    = as.integer(parsed$threads),
    elapsed_ms = as.numeric(parsed$elapsed_ms),
    summary    = .merton_list_to_row_df(parsed$summary),
    rows       = .merton_records_to_df(parsed$rows),
    kmv_window = if (!is.null(parsed$kmv_window)) as.integer(parsed$kmv_window) else NULL,
    kmv_rows   = if (!is.null(parsed$kmv_rows)) .merton_records_to_df(parsed$kmv_rows) else NULL
  )
  class(res) <- c("merton_panel", "list")
  res
}

#' Merton (1974) Exact 2x2 Asset Inversion (Scalar or Vectorized)
merton_solve <- function(
  equity,
  eq_vol,
  debt,
  rate = 0.04,
  payout = 0.0,
  maturity = 1.0,
  drift = NULL,
  threads = 0L,
  binary = NULL
) {
  lens <- c(
    length(equity), length(eq_vol), length(debt),
    length(rate), length(payout), length(maturity),
    if (is.null(drift)) 1L else length(drift)
  )
  if (any(lens == 0L)) {
    stop("All numeric inputs to `merton_solve` must be non-empty.", call. = FALSE)
  }
  n <- max(lens)
  if (any(lens != 1L & lens != n)) {
    stop("Vector inputs to `merton_solve` must have length 1 or identical length N.", call. = FALSE)
  }
  if (n == 1L) {
    args <- c(
      "merton",
      "--equity", sprintf("%.17g", as.numeric(equity)),
      "--eq-vol", sprintf("%.17g", as.numeric(eq_vol)),
      "--debt", sprintf("%.17g", as.numeric(debt)),
      "--rate", sprintf("%.17g", as.numeric(rate)),
      "--payout", sprintf("%.17g", as.numeric(payout)),
      "--maturity", sprintf("%.17g", as.numeric(maturity))
    )
    if (!is.null(drift)) {
      args <- c(args, "--drift", sprintf("%.17g", as.numeric(drift)))
    }
    return(.merton_list_to_row_df(.merton_parse_json(.merton_run_cli(args, binary = binary))))
  }

  df <- data.frame(
    firm_id        = sprintf("F%d", seq_len(n)),
    period         = rep("2024-01", n),
    equity         = rep_len(as.numeric(equity), n),
    equity_vol     = rep_len(as.numeric(eq_vol), n),
    debt_face      = rep_len(as.numeric(debt), n),
    risk_free_rate = rep_len(as.numeric(rate), n),
    payout_yield   = rep_len(as.numeric(payout), n),
    maturity       = rep_len(as.numeric(maturity), n),
    stringsAsFactors = FALSE
  )
  if (!is.null(drift)) {
    df$asset_drift <- rep_len(as.numeric(drift), n)
  }
  rows <- merton_panel(df, threads = threads, binary = binary)$rows
  keep <- intersect(
    c(
      "asset_value", "asset_vol", "equity_value", "debt_value", "equity_vol",
      "d1", "d2", "dd_q", "pd_q", "dd_p", "edf_p", "debt_yield",
      "credit_spread", "lgd_q", "delta", "gamma", "vega", "rho", "theta",
      "residual_norm", "iterations", "jacobian_det"
    ),
    names(rows)
  )
  rows[, keep, drop = FALSE]
}

#' Black & Cox (1976) First-Passage Barrier Pricing
merton_black_cox <- function(
  asset,
  vol,
  debt,
  barrier,
  gamma = 0.0,
  maturity = 5.0,
  rate = 0.05,
  payout = 0.0,
  alpha = 0.0,
  drift = NULL,
  binary = NULL
) {
  args <- c(
    "black-cox",
    "--asset", sprintf("%.17g", as.numeric(asset)),
    "--vol", sprintf("%.17g", as.numeric(vol)),
    "--debt", sprintf("%.17g", as.numeric(debt)),
    "--barrier", sprintf("%.17g", as.numeric(barrier)),
    "--gamma", sprintf("%.17g", as.numeric(gamma)),
    "--maturity", sprintf("%.17g", as.numeric(maturity)),
    "--rate", sprintf("%.17g", as.numeric(rate)),
    "--payout", sprintf("%.17g", as.numeric(payout)),
    "--alpha", sprintf("%.17g", as.numeric(alpha))
  )
  if (!is.null(drift)) {
    args <- c(args, "--drift", sprintf("%.17g", as.numeric(drift)))
  }
  .merton_list_to_row_df(.merton_parse_json(.merton_run_cli(args, binary = binary)))
}

#' Leland (1994) Perpetual Endogenous Default & Optimal Capital Structure
merton_leland <- function(
  asset,
  vol,
  rate = 0.06,
  payout = 0.0,
  tax = 0.35,
  alpha = 0.50,
  coupon = NULL,
  optimize = FALSE,
  protected = FALSE,
  binary = NULL
) {
  args <- c(
    "leland",
    "--asset", sprintf("%.17g", as.numeric(asset)),
    "--vol", sprintf("%.17g", as.numeric(vol)),
    "--rate", sprintf("%.17g", as.numeric(rate)),
    "--payout", sprintf("%.17g", as.numeric(payout)),
    "--tax", sprintf("%.17g", as.numeric(tax)),
    "--alpha", sprintf("%.17g", as.numeric(alpha))
  )
  if (isTRUE(protected)) args <- c(args, "--protected")
  if (isTRUE(optimize)) {
    args <- c(args, "--optimize")
  } else {
    if (is.null(coupon)) stop("Provide `coupon` or set `optimize = TRUE`.", call. = FALSE)
    args <- c(args, "--coupon", sprintf("%.17g", as.numeric(coupon)))
  }
  .merton_list_to_row_df(.merton_parse_json(.merton_run_cli(args, binary = binary)))
}

#' Leland & Toft (1996) Finite-Maturity Rollover Debt Valuation or Optimum
merton_leland_toft <- function(
  asset,
  vol,
  rate = 0.075,
  payout = 0.07,
  maturity = 5.0,
  tax = 0.35,
  alpha = 0.50,
  coupon = NULL,
  principal = NULL,
  optimize = FALSE,
  binary = NULL
) {
  args <- c(
    "leland-toft",
    "--asset", sprintf("%.17g", as.numeric(asset)),
    "--vol", sprintf("%.17g", as.numeric(vol)),
    "--rate", sprintf("%.17g", as.numeric(rate)),
    "--payout", sprintf("%.17g", as.numeric(payout)),
    "--maturity", sprintf("%.17g", as.numeric(maturity)),
    "--tax", sprintf("%.17g", as.numeric(tax)),
    "--alpha", sprintf("%.17g", as.numeric(alpha))
  )
  if (isTRUE(optimize)) {
    args <- c(args, "--optimize")
  } else {
    if (is.null(coupon) || is.null(principal)) {
      stop("Provide both `coupon` and `principal`, or set `optimize = TRUE`.", call. = FALSE)
    }
    args <- c(
      args,
      "--coupon", sprintf("%.17g", as.numeric(coupon)),
      "--principal", sprintf("%.17g", as.numeric(principal))
    )
  }
  .merton_list_to_row_df(.merton_parse_json(.merton_run_cli(args, binary = binary)))
}

#' Parallel Multi-Firm Credit-Cycle Stress Sweep + Vasicek (2002) Credit VaR/ES
merton_stress <- function(data, model = "merton", threads = 0L, binary = NULL) {
  src <- .merton_prepare_csv(data)
  on.exit(if (src$is_temp) unlink(src$path, force = TRUE), add = TRUE)

  raw_txt <- .merton_run_cli(
    c(
      "stress",
      "--input", src$path,
      "--model", as.character(model),
      "--threads", as.character(as.integer(threads))
    ),
    binary = binary
  )
  .merton_records_to_df(.merton_parse_json(raw_txt))
}

print.merton_estimate <- function(x, ...) {
  cat(sprintf(
    "<merton_estimate: mode=%s | rows=%d | firms=%s | threads=%d | %.2f ms>\n",
    x$mode, x$n_rows, if (is.na(x$n_firms)) "NA" else as.character(x$n_firms),
    x$threads, x$elapsed_ms
  ))
  if (!is.null(x$estimates) && ncol(x$estimates) > 0L) {
    print(t(x$estimates), digits = 6)
  }
  invisible(x)
}

print.merton_panel <- function(x, ...) {
  cat(sprintf(
    "<merton_panel: rows=%d | cols=%d | kmv_rows=%d | threads=%d | %.2f ms>\n",
    x$n_rows, ncol(x$rows), if (is.null(x$kmv_rows)) 0L else nrow(x$kmv_rows),
    x$threads, x$elapsed_ms
  ))
  if (!is.null(x$summary) && ncol(x$summary) > 0L) {
    print(t(x$summary), digits = 6)
  }
  invisible(x)
}

# Runnable smoke demo when executed directly via `Rscript wrappers/r/merton.R`
if (sys.nframe() == 0L) {
  cat("Using merton binary:", merton_find_bin(), "\n")
  sol <- merton_solve(equity = 62.5, eq_vol = 0.48, debt = 100.0, rate = 0.045, payout = 0.01, drift = 0.08)
  print(sol)
  demo_df <- data.frame(
    firm_id         = c("F1", "F2", "F3"),
    period          = c("2025-12", "2025-12", "2025-12"),
    equity          = c(250.0, 18.0, 120.0),
    equity_vol      = c(0.28, 0.95, 0.32),
    short_term_debt = c(40.0, 60.0, 30.0),
    long_term_debt  = c(120.0, 100.0, 80.0),
    risk_free_rate  = c(0.045, 0.045, 0.045),
    payout_yield    = c(0.01, 0.0, 0.015),
    maturity        = c(1.0, 1.0, 1.0),
    stringsAsFactors = FALSE
  )
  est <- merton_estimate(demo_df, mode = "full", threads = 2L)
  print(est)
}
