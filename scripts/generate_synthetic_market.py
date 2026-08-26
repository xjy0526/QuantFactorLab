#!/usr/bin/env python3
"""Generate deterministic, copyright-free A-share-style demo data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DISCLAIMER = (
    "This dataset is fully synthetic and is provided only to demonstrate software behavior. "
    "It is not real A-share market data and must not be used to claim empirical investment performance."
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic QuantFactorLab demo data.")
    parser.add_argument("--output-dir", default="data/demo")
    parser.add_argument("--stocks", type=int, default=80)
    parser.add_argument("--days", type=int, default=360)
    parser.add_argument("--seed", type=int, default=20260826)
    return parser.parse_args()


def generate_synthetic_market(
    output_dir: Path,
    stocks: int = 80,
    days: int = 360,
    seed: int = 20260826,
) -> dict[str, object]:
    """Create deterministic daily, market-cap, industry, and stock-info files."""

    if stocks < 80 or days < 300:
        raise ValueError("公开 Demo 至少需要 80 只股票和 300 个交易日。")
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2017-01-02", periods=days)
    codes = [f"{600000 + index:06d}.SH" for index in range(stocks)]
    industries = np.array(["SYN_BANK", "SYN_TECH", "SYN_INDUSTRIAL", "SYN_CONSUMER", "SYN_HEALTH"])
    initial_industry = industries[np.arange(stocks) % len(industries)]

    list_dates = pd.Series(dates[0] - pd.to_timedelta(rng.integers(120, 1200, stocks), unit="D"), index=codes)
    for index in range(stocks - 8, stocks):
        list_dates.iloc[index] = dates[20 + (index - (stocks - 8)) * 8]
    delist_dates = {codes[5]: dates[-35], codes[17]: dates[-20]}

    base_price = rng.uniform(7.0, 45.0, stocks)
    shares_outstanding = rng.uniform(1.5e8, 4.0e9, stocks)
    base_volume = rng.uniform(4.0e5, 8.0e6, stocks)
    stock_sigma = rng.uniform(0.009, 0.026, stocks)
    low_vol_alpha = (stock_sigma.mean() - stock_sigma) * 0.025
    liquidity_alpha = (np.log(base_volume).mean() - np.log(base_volume)) * 0.00018
    market_returns = rng.normal(0.00015, 0.008, days)

    price = base_price.copy()
    return_history = np.zeros((stocks, 5), dtype=float)
    rows: list[dict[str, object]] = []
    cap_rows: list[dict[str, object]] = []
    for day_index, date in enumerate(dates):
        for stock_index, code in enumerate(codes):
            if date < list_dates.loc[code] or date > delist_dates.get(code, dates[-1]):
                continue

            pre_close = price[stock_index]
            is_st = bool(stock_index in {2, 31, 64} and 120 <= day_index <= 155)
            is_suspended = bool((day_index + stock_index * 17) % 251 == 0 and day_index > 5)
            limit_rate = 0.05 if is_st else 0.10
            limit_up = pre_close * (1 + limit_rate)
            limit_down = pre_close * (1 - limit_rate)
            forced_limit = 1 if (stock_index == 7 and day_index in {96, 193, 290}) else 0
            forced_limit = -1 if (stock_index == 23 and day_index in {110, 220, 330}) else forced_limit

            recent = return_history[stock_index]
            momentum = 0.12 * recent[-1]
            reversal = -0.10 * recent.mean()
            daily_return = (
                market_returns[day_index]
                + momentum
                + reversal
                + low_vol_alpha[stock_index]
                + liquidity_alpha[stock_index]
                + rng.normal(0.0, stock_sigma[stock_index])
            )
            daily_return = float(np.clip(daily_return, -limit_rate * 0.98, limit_rate * 0.98))
            if forced_limit:
                daily_return = forced_limit * limit_rate

            if is_suspended:
                open_price = high = low = close = pre_close
                volume = 0.0
                amount = 0.0
                daily_return = 0.0
            else:
                overnight = float(np.clip(0.25 * market_returns[day_index] + rng.normal(0, 0.004), -0.025, 0.025))
                open_price = pre_close * (1 + overnight)
                close = pre_close * (1 + daily_return)
                if forced_limit:
                    close = limit_up if forced_limit > 0 else limit_down
                spread = abs(rng.normal(0.009, 0.004)) + abs(daily_return) * 0.15
                high = max(open_price, close) * (1 + spread)
                low = min(open_price, close) * max(0.5, 1 - spread)
                volume = base_volume[stock_index] * np.exp(rng.normal(0, 0.35) + 4.5 * abs(daily_return))
                amount = volume * (open_price + close + high + low) / 4

            price[stock_index] = close
            return_history[stock_index] = np.roll(return_history[stock_index], -1)
            return_history[stock_index, -1] = daily_return
            rows.append(
                {
                    "date": date,
                    "code": code,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "pre_close": pre_close,
                    "volume": volume,
                    "amount": amount,
                    "adj_factor": 1.0,
                    "is_st": is_st,
                    "is_suspended": is_suspended,
                    "list_date": list_dates.loc[code],
                    "limit_up": limit_up,
                    "limit_down": limit_down,
                }
            )
            cap_rows.append(
                {
                    "date": date,
                    "code": code,
                    "market_cap": shares_outstanding[stock_index] * close,
                }
            )

    industry_rows: list[dict[str, object]] = []
    for stock_index, code in enumerate(codes):
        industry_rows.append(
            {
                "code": code,
                "industry": initial_industry[stock_index],
                "effective_date": dates[0] - pd.Timedelta(days=30),
                "announcement_date": dates[0] - pd.Timedelta(days=20),
            }
        )
        if stock_index % 13 == 0:
            industry_rows.append(
                {
                    "code": code,
                    "industry": industries[(stock_index + 1) % len(industries)],
                    "effective_date": dates[180],
                    "announcement_date": dates[185],
                }
            )

    stock_info = pd.DataFrame(
        {
            "code": codes,
            "name": [f"SYNTHETIC_{index:03d}" for index in range(stocks)],
            "list_date": [list_dates.loc[code] for code in codes],
        }
    )
    market = pd.DataFrame(rows).sort_values(["code", "date"])
    market_cap = pd.DataFrame(cap_rows).sort_values(["code", "date"])
    industry = pd.DataFrame(industry_rows).sort_values(["code", "announcement_date"])
    market.to_parquet(output_dir / "market_daily.parquet", index=False)
    market_cap.to_parquet(output_dir / "market_cap.parquet", index=False)
    industry.to_csv(output_dir / "industry.csv", index=False, encoding="utf-8-sig")
    stock_info.to_csv(output_dir / "stock_info.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "schema_version": "1.0",
        "data_mode": "synthetic_demo",
        "demo_only": True,
        "disclaimer": DISCLAIMER,
        "seed": seed,
        "stocks": stocks,
        "trading_days": days,
        "records": len(market),
        "start_date": dates.min().date().isoformat(),
        "end_date": dates.max().date().isoformat(),
        "files": ["market_daily.parquet", "market_cap.parquet", "industry.csv", "stock_info.csv"],
        "embedded_structures": ["momentum", "short_term_reversal", "low_volatility", "liquidity"],
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    """Generate the demo dataset from command-line arguments."""

    args = _parse_args()
    metadata = generate_synthetic_market(Path(args.output_dir), args.stocks, args.days, args.seed)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
