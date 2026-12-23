#!/usr/bin/env python3
"""Figures for the 2002-2008 housing / commodity article.

Every series comes from FRED (St. Louis Fed) as CSV, cached locally so a rerun
is offline and the numbers are reproducible. Two PNGs per figure: light and
dark, to match the Stack theme's html[data-scheme="dark"] toggle.

No chart carries a title: titles state findings, and the findings are the
author's to write. What is here is axes, units, series names, dates, sources.

    python3 scripts/figures_crisis_2002_2008.py --out content/post/subprimes
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import matplotlib as mpl
import pandas as pd

mpl.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# FRED ids. ICE LIBOR was withdrawn from FRED, so the 6-month London
# interbank dollar rate is taken from the H.15 Eurodollar deposit series
# (MED6), the same market and, over 2002-2008, within a few basis points.
SERIES = {
    "SPCS20RSA": "Case-Shiller 20-city home price index, SA",
    "DCOILWTICO": "WTI spot, $/bbl",
    "PCOPPUSDM": "Copper, $/t",
    "PMAIZMTUSDM": "Corn, $/t",
    "PALLFNFINDEXM": "IMF all-commodity price index",
    "FEDFUNDS": "Effective federal funds rate",
    "CPIAUCSL": "CPI-U, all items, SA",
    "MED6": "6-month Eurodollar deposit rate, London",
    "DGS10": "10-year Treasury constant maturity",
    "MORTGAGE30US": "30-year fixed mortgage rate",
    "TEDRATE": "TED spread",
    "TWEXMMTH": "Trade-weighted dollar, major currencies",
    "DRSFRMACBS": "Delinquency rate, single-family residential mortgages",
}

# --- palette (dataviz skill reference instance, validated in both modes) -----
LIGHT = {
    "surface": "#fcfcfb",
    "text": "#0b0b0b",
    "muted": "#52514e",
    "grid": "#e6e5e1",
    "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"],
}
DARK = {
    "surface": "#1a1a19",
    "text": "#ffffff",
    "muted": "#c3c2b7",
    "grid": "#2e2e2c",
    "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"],
}

# Lines cross, so every multi-series chart is validated on the ALL-pairs
# list, not the adjacent one. Only the first three slots clear that bar in
# both modes, which caps every chart at three series; the fourth commodity
# story is faceted instead of coloured (validate_palette.js --pairs all).
PRICE_SLOT = {
    "Case-Shiller 20-city": 0,
    "WTI crude": 1,
    "IMF all-commodity index": 2,
    "Dollar, major currencies": 0,
}
RATE_SLOT = {
    "Fed funds, effective": 0,
    "Fed funds, real (ex-post CPI)": 1,
    "6-month Eurodollar (London)": 0,
    "30-year fixed mortgage": 1,
    "10-year Treasury": 2,
}

START, END = "2002-01-01", "2009-12-31"


def fetch(series_id: str, cache: Path) -> pd.Series:
    path = cache / f"{series_id}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FRED_CSV.format(series_id), timeout=60) as r:
            path.write_bytes(r.read())
    df = pd.read_csv(path, na_values=["."], parse_dates=["observation_date"])
    return df.set_index("observation_date").iloc[:, 0].dropna()


def monthly(s: pd.Series) -> pd.Series:
    return s.resample("MS").mean().dropna()


def index_to(s: pd.Series, base: str) -> pd.Series:
    return s / s.loc[base] * 100.0


def deflate(s: pd.Series, cpi: pd.Series) -> pd.Series:
    cpi_m = monthly(cpi).reindex(s.index).ffill()
    return s / cpi_m


# --- drawing ----------------------------------------------------------------

def new_axes(theme: dict, height: float = 4.4):
    fig, ax = plt.subplots(figsize=(8.0, height), dpi=200)
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    ax.grid(True, which="major", color=theme["grid"], linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme["grid"])
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(colors=theme["muted"], labelsize=9, length=3, width=0.7)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(theme["muted"])
    return fig, ax


def finish(fig, ax, theme: dict, ylabel: str, source: str, out: Path,
           legend: bool, ncol: int = 3, year_axis: bool = True):
    ax.set_ylabel(ylabel, color=theme["muted"], fontsize=9.5, labelpad=8)
    if year_axis:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if legend:
        leg = ax.legend(
            loc="upper left", frameon=False, fontsize=9, ncol=ncol,
            handlelength=1.6, columnspacing=1.4, borderaxespad=0.0,
            bbox_to_anchor=(0.0, 1.14),
        )
        for text in leg.get_texts():
            text.set_color(theme["muted"])
    fig.text(0.013, 0.015, source, color=theme["muted"], fontsize=7.5, ha="left")
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 1.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def mark_dates(ax, theme: dict, events: list[tuple[str, str]]):
    """Vertical hairlines at factual dates, labelled with the date only."""
    lo, hi = ax.get_ylim()
    # Stagger: close-together events would otherwise overprint each other.
    for i, (when, label) in enumerate(events):
        x = pd.Timestamp(when)
        ax.axvline(x, color=theme["muted"], linewidth=0.7, alpha=0.45)
        ax.annotate(
            label, xy=(x, hi), xytext=(3, -4 - 13 * i), textcoords="offset points",
            color=theme["muted"], fontsize=7.5, va="top", ha="left",
        )
    ax.set_ylim(lo, hi)


def highlight_window(ax, theme: dict, start: str, end: str, label: str | None = None):
    """Shade the window the surrounding text is commenting on.

    Full-period charts are kept for comparability across the article, so the
    eye needs telling which slice the paragraph is about; without this it goes
    to the most dramatic feature instead, several sections early."""
    lo, hi = ax.get_ylim()
    x0, x1 = pd.Timestamp(start), pd.Timestamp(end)
    ax.axvspan(x0, x1, color=theme["muted"], alpha=0.085, linewidth=0, zorder=0)
    if label:
        ax.annotate(
            label, xy=(x0 + (x1 - x0) / 2, hi), xytext=(0, -5),
            textcoords="offset points", color=theme["muted"], fontsize=7.5,
            va="top", ha="center",
        )
    ax.set_ylim(lo, hi)


def endpoint_labels(ax, theme: dict, series: dict[str, pd.Series]):
    """Direct labels at the right edge, in text ink, de-collided vertically."""
    items = sorted(((s.iloc[-1], name) for name, s in series.items()), reverse=True)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    gap, prev = span * 0.06, None
    for value, name in items:
        y = value if prev is None else min(value, prev - gap)
        prev = y
        ax.annotate(
            name, xy=(series[name].index[-1], y), xytext=(6, 0),
            textcoords="offset points", color=theme["muted"], fontsize=8.5,
            va="center", ha="left", annotation_clip=False,
        )


def plot_lines(ax, theme: dict, slots: dict, series: dict[str, pd.Series]):
    for name, s in series.items():
        ax.plot(
            s.index, s.values, linewidth=1.8, solid_capstyle="round",
            color=theme["series"][slots[name]], label=name,
        )


# --- figures ----------------------------------------------------------------

def fig_rates(data, theme, out):
    """The nominal policy path alone. The real rate lives in fig_real_rate;
    carrying it here too would plot the same series twice in one article."""
    series = {"Fed funds, effective": data["FEDFUNDS"].loc[START:END]}
    fig, ax = new_axes(theme)
    plot_lines(ax, theme, RATE_SLOT, series)
    ax.set_ylim(0, 6.2)
    highlight_window(ax, theme, "2002-01-01", "2004-06-30")
    mark_dates(ax, theme, [("2004-06-30", "Jun 2004"), ("2006-06-29", "Jun 2006"),
                           ("2007-09-18", "Sep 2007")])
    endpoint_labels(ax, theme, series)
    finish(fig, ax, theme, "percent",
           "Source: FRED (FEDFUNDS), monthly averages.",
           out, legend=False)


def fig_real_rate(data, theme, out):
    """The real policy rate alone, 2002-2010. Single series, so the sign is
    carried by a diverging fill around zero (blue above, red below) rather
    than by a second colour that would mean a second entity."""
    cpi_yoy = data["CPIAUCSL"].pct_change(12) * 100
    s = (data["FEDFUNDS"] - cpi_yoy).dropna().loc["2002-01-01":"2010-12-31"]
    pos = theme["series"][0]
    neg = "#e34948" if theme is LIGHT else "#e66767"
    fig, ax = new_axes(theme, height=4.4)
    ax.fill_between(s.index, 0, s.values, where=(s.values >= 0),
                    color=pos, alpha=0.16, linewidth=0, interpolate=True)
    ax.fill_between(s.index, 0, s.values, where=(s.values < 0),
                    color=neg, alpha=0.18, linewidth=0, interpolate=True)
    ax.plot(s.index, s.values, linewidth=1.8, color=pos, solid_capstyle="round")
    ax.axhline(0, color=theme["muted"], linewidth=1.0, alpha=0.6)
    finish(fig, ax, theme, "percent",
           "Source: FRED (FEDFUNDS minus CPIAUCSL year-on-year), monthly. "
           "Ex-post real rate, headline CPI. Below the zero line, cash and "
           "short bonds lose purchasing power.",
           out, legend=False)


def fig_prices(data, theme, out, real: bool):
    cpi = data["CPIAUCSL"]
    raw = {
        "Case-Shiller 20-city": monthly(data["SPCS20RSA"]),
        "WTI crude": monthly(data["DCOILWTICO"]),
        "IMF all-commodity index": monthly(data["PALLFNFINDEXM"]),
    }
    series = {}
    for name, s in raw.items():
        s = deflate(s, cpi) if real else s
        series[name] = index_to(s, "2002-01-01").loc[START:END]
    fig, ax = new_axes(theme, height=4.6)
    plot_lines(ax, theme, PRICE_SLOT, series)
    ax.axhline(100, color=theme["muted"], linewidth=0.9, alpha=0.6)
    # Log scale: oil moves 5x and housing 1.5x, so equal vertical distance has
    # to mean equal percentage change or the housing line is unreadable.
    ax.set_yscale("log")
    ax.set_yticks([100, 150, 200, 300, 400, 500])
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    endpoint_labels(ax, theme, series)
    unit = ("index, Jan 2002 = 100, CPI-deflated, log scale" if real
            else "index, Jan 2002 = 100, nominal, log scale")
    note = ("Source: FRED (SPCS20RSA, DCOILWTICO, PALLFNFINDEXM"
            + (", CPIAUCSL" if real else "") + "). Monthly averages. "
            "The IMF index is a spot index, not an investable total-return index.")
    finish(fig, ax, theme, unit, note, out, legend=True, ncol=3)


def fig_commodities_facet(data, theme, out):
    """Three commodities, one panel each: faceted rather than colour-coded,
    because four or more crossing lines cannot clear the all-pairs floors."""
    cpi = data["CPIAUCSL"]
    panels = {
        "WTI crude": monthly(data["DCOILWTICO"]),
        "Copper": monthly(data["PCOPPUSDM"]),
        "Corn": monthly(data["PMAIZMTUSDM"]),
    }
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=200, sharey=True)
    fig.patch.set_facecolor(theme["surface"])
    for ax, (name, raw) in zip(axes, panels.items()):
        s = index_to(deflate(raw, cpi), "2002-01-01").loc[START:END]
        ax.set_facecolor(theme["surface"])
        ax.grid(True, color=theme["grid"], linewidth=0.7, linestyle="-")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(theme["grid"])
            ax.spines[side].set_linewidth(0.7)
        ax.tick_params(colors=theme["muted"], labelsize=8.5, length=3, width=0.7)
        ax.plot(s.index, s.values, linewidth=1.7, color=theme["series"][0],
                solid_capstyle="round")
        ax.axhline(100, color=theme["muted"], linewidth=0.9, alpha=0.6)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.annotate(name, xy=(0.02, 0.95), xycoords="axes fraction",
                    color=theme["muted"], fontsize=9.5, va="top", ha="left")
    axes[0].set_ylabel("index, Jan 2002 = 100\nCPI-deflated",
                       color=theme["muted"], fontsize=9, labelpad=8)
    fig.text(0.013, 0.02, "Source: FRED (DCOILWTICO, PCOPPUSDM, PMAIZMTUSDM, "
             "CPIAUCSL). Monthly averages, shared vertical scale.",
             color=theme["muted"], fontsize=7.5, ha="left")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def fig_decoupling(data, theme, out):
    cpi = data["CPIAUCSL"]
    series = {
        "Case-Shiller 20-city": index_to(
            deflate(monthly(data["SPCS20RSA"]), cpi), "2002-01-01").loc["2005-01-01":"2009-06-30"],
        "IMF all-commodity index": index_to(
            deflate(monthly(data["PALLFNFINDEXM"]), cpi), "2002-01-01").loc["2005-01-01":"2009-06-30"],
    }
    fig, ax = new_axes(theme)
    plot_lines(ax, theme, PRICE_SLOT, series)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    endpoint_labels(ax, theme, series)
    finish(fig, ax, theme, "index, Jan 2002 = 100, CPI-deflated",
           "Source: FRED (SPCS20RSA, PALLFNFINDEXM, CPIAUCSL). Monthly averages.",
           out, legend=True, ncol=2, year_axis=False)


def fig_ted(data, theme, out):
    s = data["TEDRATE"].loc[START:"2009-12-31"]
    fig, ax = new_axes(theme)
    ax.plot(s.index, s.values, linewidth=1.4, color=theme["series"][0],
            solid_capstyle="round", label="TED spread")
    mark_dates(ax, theme, [("2007-08-09", "9 Aug 2007"), ("2008-03-16", "16 Mar 2008"),
                           ("2008-09-15", "15 Sep 2008")])
    finish(fig, ax, theme, "percentage points",
           "Source: FRED (TEDRATE), daily. 3-month LIBOR minus 3-month Treasury bill.",
           out, legend=False)


def fig_arm(data, theme, out):
    series = {
        "6-month Eurodollar (London)": data["MED6"].loc[START:"2009-12-31"],
        "30-year fixed mortgage": monthly(data["MORTGAGE30US"]).loc[START:END],
        "10-year Treasury": monthly(data["DGS10"]).loc[START:END],
    }
    fig, ax = new_axes(theme, height=4.8)
    plot_lines(ax, theme, RATE_SLOT, series)
    endpoint_labels(ax, theme, series)
    finish(fig, ax, theme, "percent",
           "Source: FRED (MED6, MORTGAGE30US, DGS10), monthly averages. "
           "MED6 stands in for 6-month USD LIBOR, withdrawn from FRED.",
           out, legend=True, ncol=2)


def fig_mortgage_spread(data, theme, out, window=None):
    m = monthly(data["MORTGAGE30US"])
    t = monthly(data["DGS10"])
    s = (m - t).dropna().loc[START:END]
    fig, ax = new_axes(theme)
    ax.plot(s.index, s.values, linewidth=1.8, color=theme["series"][0],
            solid_capstyle="round")
    if window:
        highlight_window(ax, theme, *window)
    finish(fig, ax, theme, "percentage points",
           "Source: FRED (MORTGAGE30US minus DGS10), monthly averages.",
           out, legend=False)


def fig_dollar_oil(data, theme, out):
    series = {
        "Dollar, major currencies": index_to(
            data["TWEXMMTH"], "2002-01-01").loc[START:END],
        "WTI crude": index_to(monthly(data["DCOILWTICO"]), "2002-01-01").loc[START:END],
    }
    fig, ax = new_axes(theme)
    plot_lines(ax, theme, PRICE_SLOT, series)
    ax.axhline(100, color=theme["muted"], linewidth=0.9, alpha=0.6)
    ax.set_yscale("log")
    ax.set_yticks([60, 80, 100, 150, 200, 300, 400, 600])
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    endpoint_labels(ax, theme, series)
    finish(fig, ax, theme, "index, Jan 2002 = 100, nominal, log scale",
           "Source: FRED (TWEXMMTH, DCOILWTICO), monthly. The major-currencies "
           "index excludes the pegged renminbi.", out, legend=True, ncol=2)


def fig_delinquency(data, theme, out):
    s = data["DRSFRMACBS"].loc[START:END]
    fig, ax = new_axes(theme)
    ax.plot(s.index, s.values, linewidth=1.8, color=theme["series"][0],
            solid_capstyle="round", marker="o", markersize=3.2,
            markerfacecolor=theme["surface"], markeredgewidth=1.2,
            markeredgecolor=theme["series"][0])
    finish(fig, ax, theme, "percent of balances",
           "Source: FRED (DRSFRMACBS), quarterly, all commercial banks.",
           out, legend=False)


FIGURES = {
    "fed-funds-effective": fig_rates,
    "real-policy-rate": fig_real_rate,
    "housing-vs-commodities-real": lambda d, t, o: fig_prices(d, t, o, real=True),
    "housing-vs-commodities-nominal": lambda d, t, o: fig_prices(d, t, o, real=False),
    "commodities-facet": fig_commodities_facet,
    "housing-commodities-decoupling": fig_decoupling,
    "ted-spread": fig_ted,
    "arm-and-mortgage-rates": fig_arm,
    "mortgage-treasury-spread": lambda d, t, o: fig_mortgage_spread(
        d, t, o, window=("2004-01-01", "2006-12-31")),
    "mortgage-treasury-spread-recovery": lambda d, t, o: fig_mortgage_spread(
        d, t, o, window=("2008-11-25", "2009-12-31")),
    "dollar-and-oil": fig_dollar_oil,
    "mortgage-delinquency": fig_delinquency,
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="content/post/subprimes", type=Path)
    p.add_argument("--cache", default=Path("scripts/.fred-cache"), type=Path)
    args = p.parse_args()

    data = {sid: fetch(sid, args.cache) for sid in SERIES}

    for name, fn in FIGURES.items():
        for suffix, theme in (("", LIGHT), ("-dark", DARK)):
            out = args.out / f"{name}{suffix}.png"
            fn(data, theme, out)
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
