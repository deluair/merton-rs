*! version 0.1.0  29dec2026
*! merton - Zero-dependency Stata wrapper for the pure-Rust `merton` (`merton-cli`) engine
*!
*! Syntax (Panel mode - exports current dataset or reads CSV directly):
*!   merton [varlist] [if] [in] [, Mode(string) Threads(integer 0) Window(integer 12)
*!          Ppy(real 12.0) Horizon(real 1.0) Ltdweight(real 0.5)
*!          Input(string) Savejson(string) Bin(string) Quietly]
*!
*! Syntax (Single-firm Merton 1974 2x2 inversion mode):
*!   merton, Equity(real) Eqvol(real) Debt(real) [Rate(real 0.04) Payout(real 0.0)
*!          Maturity(real 1.0) Drift(real) Savejson(string) Bin(string) Quietly]
*!
*! Stored results:
*!   Populates both e() and r() scalars/macros (e.g., e(mean_asset_value),
*!   e(mean_asset_vol), e(mean_dd_p), e(mean_edf_p), e(debt_weighted_spread_bps),
*!   e(max_newton_residual), r(mean_dd_p), r(mean_edf_p), ...).

program define merton, eclass
    version 14.0

    syntax [varlist(default=none)] [if] [in] [, ///
        Mode(string) ///
        Threads(integer 0) ///
        Window(integer 12) ///
        Ppy(real 12.0) ///
        Horizon(real 1.0) ///
        Ltdweight(real 0.5) ///
        Input(string) ///
        Savejson(string) ///
        Bin(string) ///
        Equity(string) ///
        Eqvol(string) ///
        Debt(string) ///
        Rate(real 0.04) ///
        Payout(real 0.0) ///
        Maturity(real 1.0) ///
        Drift(string) ///
        Quietly ///
    ]

    local cmdline `"merton `0'"'

    * Resolve compiled Rust `merton` binary
    _merton_find_bin, bin(`"`bin'"')
    local bin_path `"`r(bin)'"'

    tempfile tmp_csv tmp_json tmp_out tmp_err
    local is_scalar = (`"`equity'"' != "" | `"`eqvol'"' != "" | `"`debt'"' != "")

    if `is_scalar' {
        * -------------------------------------------------------------------
        * Single-firm Merton (1974) 2x2 Newton-Raphson inversion
        * -------------------------------------------------------------------
        if `"`equity'"' == "" | `"`eqvol'"' == "" | `"`debt'"' == "" {
            di as err "Single-firm mode requires equity(), eqvol(), and debt()."
            exit 198
        }
        confirm number `equity'
        confirm number `eqvol'
        confirm number `debt'

        local cli_args `"merton --equity `equity' --eq-vol `eqvol' --debt `debt' --rate `rate' --payout `payout' --maturity `maturity'"'
        if `"`drift'"' != "" {
            confirm number `drift'
            local cli_args `"`cli_args' --drift `drift'"'
        }

        if "`c(os)'" == "Windows" {
            quietly shell ""`bin_path'" `cli_args' > "`tmp_json'" 2> "`tmp_err'""
        }
        else {
            quietly shell "`bin_path'" `cli_args' > "`tmp_json'" 2> "`tmp_err'"
        }
    }
    else {
        * -------------------------------------------------------------------
        * Panel estimation mode via temporary CSV + `shell`
        * -------------------------------------------------------------------
        if `"`mode'"' == "" local mode "auto"
        if !inlist(`"`mode'"', "auto", "merton", "kmv", "full", "stress", "edgar") {
            di as err `"invalid mode(`mode'); expected auto|merton|kmv|full|stress|edgar"'
            exit 198
        }
        if `threads' < 0 {
            di as err "threads() must be >= 0"
            exit 198
        }
        if `window' < 3 {
            di as err "window() must be >= 3"
            exit 198
        }
        if `ppy' <= 0 | `horizon' <= 0 | `ltdweight' < 0 {
            di as err "ppy() and horizon() must be > 0; ltdweight() must be >= 0"
            exit 198
        }

        if `"`input'"' != "" {
            confirm file `"`input'"'
            local csv_path `"`input'"'
        }
        else {
            if _N == 0 {
                di as err "no observations in memory; load a panel dataset or pass input(filename.csv)"
                exit 2000
            }
            marksample touse, novarlist
            quietly count if `touse'
            if r(N) == 0 {
                di as err "no observations satisfy [if]/[in] condition"
                exit 2000
            }

            * Export full IEEE-754 double precision without mutating active dataset
            preserve
            quietly keep if `touse'
            if `"`varlist'"' != "" {
                quietly keep `varlist'
            }
            capture quietly ds, has(type numeric)
            if _rc == 0 & `"`r(varlist)'"' != "" {
                local numvars `"`r(varlist)'"'
                foreach v of local numvars {
                    quietly format `v' %20.0g
                }
            }
            quietly export delimited using `"`tmp_csv'"', nolabel replace
            restore
            local csv_path `"`tmp_csv'"'
        }

        local opt_args "--mode `mode' --threads `threads' --window `window' --ppy `ppy' --horizon `horizon' --ltd-weight `ltdweight'"

        if "`c(os)'" == "Windows" {
            quietly shell ""`bin_path'" estimate --input "`csv_path'" `opt_args' --output "`tmp_json'" > "`tmp_out'" 2> "`tmp_err'""
        }
        else {
            quietly shell "`bin_path'" estimate --input "`csv_path'" `opt_args' --output "`tmp_json'" > "`tmp_out'" 2> "`tmp_err'"
        }
    }

    * Verify Rust binary produced a valid JSON payload
    local ok_json = 0
    mata: st_local("ok_json", strofreal(_merton_file_nonempty(st_local("tmp_json"))))
    if `ok_json' == 0 {
        di as err "merton CLI execution failed (binary: `bin_path')."
        mata: _merton_display_errfile(st_local("tmp_err"))
        exit 198
    }

    if `"`savejson'"' != "" {
        quietly copy `"`tmp_json'"' `"`savejson'"', replace
    }

    * Populate e() scalars and macros directly from JSON via pure Mata
    ereturn clear
    mata: _merton_load_json(st_local("tmp_json"))
    ereturn local cmd "merton"
    ereturn local cmdline `"`cmdline'"'
    ereturn local bin `"`bin_path'"'

    * Concise Stata summary table unless quietly specified
    if "`quietly'" == "" {
        di as txt "{hline 72}"
        di as res "merton-rs" as txt " (pure Rust structural credit risk engine)"
        di as txt "{hline 72}"
        if `is_scalar' {
            di as txt "Mode               : " as res "`e(mode)'"
            di as txt "Asset Value (V)    : " as res %14.6f e(asset_value)
            di as txt "Asset Vol (sigma_A): " as res %14.6f e(asset_vol)
            di as txt "Distance-to-Def P  : " as res %14.6f e(dd_p)
            di as txt "EDF (P-measure)    : " as res %14.6f e(edf_p)
            di as txt "Credit Spread      : " as res %14.6f e(credit_spread)
            di as txt "Newton Residual    : " as res %14.3e e(residual_norm)
            di as txt "Iterations         : " as res %14.0f e(iterations)
        }
        else {
            di as txt "Mode               : " as res "`e(mode)'" ///
               as txt "  (threads = " as res %1.0f e(threads) ///
               as txt ", elapsed = " as res %7.2f e(elapsed_ms) as txt " ms)"
            di as txt "Observations (N)   : " as res %14.0fc e(N)
            if !missing(e(n_firms)) {
                di as txt "Firms              : " as res %14.0fc e(n_firms)
            }
            if !missing(e(mean_asset_value)) {
                di as txt "Mean Asset Value   : " as res %14.4f e(mean_asset_value)
                di as txt "Mean Asset Vol     : " as res %14.6f e(mean_asset_vol)
                di as txt "Mean DD (P)        : " as res %14.6f e(mean_dd_p)
                di as txt "Mean EDF (P)       : " as res %14.6f e(mean_edf_p)
                di as txt "DW Spread (bps)    : " as res %14.4f e(debt_weighted_spread_bps)
                di as txt "Max Newton Resid   : " as res %14.3e e(max_newton_residual)
            }
            else if !missing(e(mean_implied_dd_p)) {
                di as txt "Mean Implied DD(P) : " as res %14.6f e(mean_implied_dd_p)
                di as txt "Mean Implied EDF(P): " as res %14.6f e(mean_implied_edf_p)
                di as txt "Mean Spread (bps)  : " as res %14.4f e(mean_merton_spread_bps)
            }
        }
        di as txt "{hline 72}"
    }

    * Mirror all e() scalars and macros into r() as the final step
    _merton_export_r
end

* ---------------------------------------------------------------------------
* Internal helper: locate compiled `merton` binary across env, target, PATH
* ---------------------------------------------------------------------------
program define _merton_find_bin, rclass
    syntax [, Bin(string)]

    local exe = cond("`c(os)'" == "Windows", ".exe", "")

    if `"`bin'"' != "" {
        return local bin `"`bin'"'
        exit
    }

    local env_bin : environment MERTON_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin `"`env_bin'"'
            exit
        }
    }

    local env_cli : environment MERTON_CLI
    if `"`env_cli'"' != "" {
        capture confirm file `"`env_cli'"'
        if _rc == 0 {
            return local bin `"`env_cli'"'
            exit
        }
    }

    local cargo_dir : environment CARGO_TARGET_DIR
    if `"`cargo_dir'"' != "" {
        foreach prof in release debug {
            foreach nm in merton merton-cli {
                local cand `"`cargo_dir'/`prof'/`nm'`exe'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    * Check repo-relative target directory derived from merton.ado location
    capture quietly findfile merton.ado
    if _rc == 0 {
        local ado_fn `"`r(fn)'"'
        local ado_dir = subinstr(`"`ado_fn'"', char(92), "/", .)
        local repo_root = subinstr(`"`ado_dir'"', "/wrappers/stata/merton.ado", "", .)
        if `"`repo_root'"' != `"`ado_dir'"' {
            foreach prof in release debug {
                foreach nm in merton merton-cli {
                    local cand `"`repo_root'/target/`prof'/`nm'`exe'"'
                    capture confirm file `"`cand'"'
                    if _rc == 0 {
                        return local bin `"`cand'"'
                        exit
                    }
                }
            }
        }
    }

    * Check current working directory target/{release,debug}
    foreach base in "." ".." "../.." {
        foreach prof in release debug {
            foreach nm in merton merton-cli {
                local cand `"`base'/target/`prof'/`nm'`exe'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    * Fallback to `merton` on system PATH
    return local bin `"merton`exe'"'
end

* ---------------------------------------------------------------------------
* Internal helper: mirror e() scalars & macros to r()
* ---------------------------------------------------------------------------
program define _merton_export_r, rclass
    mata: _merton_copy_e_to_r()
end

* ---------------------------------------------------------------------------
* Pure Mata JSON parser & e()/r() marshaling (zero external SSC packages)
* ---------------------------------------------------------------------------
version 14.0
mata:
mata set matastrict on

real scalar _merton_file_nonempty(string scalar path)
{
    real scalar fh
    string matrix rawline
    if (!fileexists(path)) return(0)
    fh = fopen(path, "r")
    rawline = fget(fh)
    fclose(fh)
    return(rawline != J(0, 0, ""))
}

void _merton_display_errfile(string scalar path)
{
    real scalar fh, shown
    string matrix rawline
    string scalar s
    if (!fileexists(path)) return
    fh = fopen(path, "r")
    shown = 0
    while ((rawline = fget(fh)) != J(0, 0, "") && shown < 20) {
        s = rawline
        if (strtrim(s) != "") {
            errprintf("  %s\n", s)
            shown = shown + 1
        }
    }
    fclose(fh)
}

void _merton_load_json(string scalar path)
{
    real scalar fh, depth, arr_depth, in_estimates
    real scalar q1, q2, colon, slen, val
    string matrix rawline
    string scalar s, c1, rest, key, after_key, raw_val, sval, sname

    fh = fopen(path, "r")
    depth = 0
    arr_depth = 0
    in_estimates = 0

    while ((rawline = fget(fh)) != J(0, 0, "")) {
        s = strtrim(rawline)
        if (s == "") continue

        c1 = substr(s, 1, 1)
        if (c1 == "{") {
            depth = depth + 1
            continue
        }
        if (c1 == "}") {
            depth = depth - 1
            if (depth < 2) in_estimates = 0
            continue
        }
        if (c1 == "[") {
            arr_depth = arr_depth + 1
            continue
        }
        if (c1 == "]") {
            if (arr_depth > 0) arr_depth = arr_depth - 1
            continue
        }

        q1 = strpos(s, char(34))
        if (q1 == 0) continue
        rest = substr(s, q1 + 1, .)
        q2 = strpos(rest, char(34))
        if (q2 == 0) continue
        key = substr(rest, 1, q2 - 1)
        after_key = substr(rest, q2 + 1, .)
        colon = strpos(after_key, ":")
        if (colon == 0) continue

        raw_val = strtrim(substr(after_key, colon + 1, .))
        slen = strlen(raw_val)
        if (slen > 0 && substr(raw_val, slen, 1) == ",") {
            raw_val = strtrim(substr(raw_val, 1, slen - 1))
        }

        if (raw_val == "{") {
            if (depth == 1 && arr_depth == 0 && key == "estimates") {
                in_estimates = 1
            }
            depth = depth + 1
            continue
        }
        if (raw_val == "[") {
            arr_depth = arr_depth + 1
            continue
        }
        if (raw_val == "{}" || raw_val == "[]" || raw_val == "null") {
            continue
        }

        // Only capture top-level scalars/macros and scalars inside "estimates"
        if (arr_depth > 0) continue
        if (!(depth == 1 || (depth == 2 && in_estimates == 1))) continue

        sname = strtoname(key)
        if (strlen(sname) > 32) sname = substr(sname, 1, 32)

        slen = strlen(raw_val)
        if (slen >= 2 && substr(raw_val, 1, 1) == char(34) && substr(raw_val, slen, 1) == char(34)) {
            sval = substr(raw_val, 2, slen - 2)
            st_global("e(" + sname + ")", sval)
        }
        else if (raw_val == "true") {
            st_numscalar("e(" + sname + ")", 1)
        }
        else if (raw_val == "false") {
            st_numscalar("e(" + sname + ")", 0)
        }
        else {
            val = strtoreal(raw_val)
            if (!missing(val)) {
                st_numscalar("e(" + sname + ")", val)
                if (sname == "n_rows") {
                    st_numscalar("e(N)", val)
                }
            }
        }
    }

    fclose(fh)
}

void _merton_copy_e_to_r()
{
    string colvector names
    real scalar i

    names = st_dir("e()", "numscalar", "*")
    for (i = 1; i <= rows(names); i++) {
        st_numscalar("r(" + names[i] + ")", st_numscalar("e(" + names[i] + ")"))
    }

    names = st_dir("e()", "macro", "*")
    for (i = 1; i <= rows(names); i++) {
        st_global("r(" + names[i] + ")", st_global("e(" + names[i] + ")"))
    }
}
end
