import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize


def fetch_usd_weekly_returns(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """Downloads price data, converts BIST TRY assets to USD, and resamples to weekly log returns."""
    raw = yf.download(tickers + ["TRY=X"], period=period, auto_adjust=True, progress=False)["Close"]

    for ticker in tickers:
        if ticker.endswith(".IS"):
            raw[ticker] = raw[ticker] / raw["TRY=X"]

    prices_usd = raw[tickers].dropna()
    weekly_log_returns = np.log(prices_usd.resample("W-FRI").last()).diff().dropna()
    return weekly_log_returns


def run_pca_diagnostics(cov_matrix: np.ndarray, corr_matrix: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Computes annualized portfolio volatility and the top eigenvalue variance share."""
    port_vol = float(np.sqrt(weights.T @ cov_matrix @ weights))
    eigenvalues, _ = np.linalg.eigh(corr_matrix)
    top_mode_share = float(eigenvalues[-1] / np.sum(eigenvalues))
    return port_vol, top_mode_share


def optimize_max_sharpe(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    init_weights: np.ndarray,
    rf_rate: float = 0.042,
    bounds: tuple[float, float] = (0.05, 0.35),
) -> np.ndarray:
    """Solves for Markowitz Maximum-Sharpe weights using SLSQP with position caps."""
    def neg_sharpe(w: np.ndarray) -> float:
        port_ret = np.dot(w, expected_returns)
        port_vol = np.sqrt(w.T @ cov_matrix @ w)
        return -(port_ret - rf_rate) / port_vol

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    weight_bounds = [bounds for _ in range(len(init_weights))]

    result = minimize(
        neg_sharpe,
        x0=init_weights,
        method="SLSQP",
        bounds=weight_bounds,
        constraints=constraints,
    )
    return result.x


def main() -> None:
    holdings_usd = {
        "AMD": 3126.78,
        "ASELS.IS": 2600.00,
        "NVDA": 1170.26,
        "SPY": 987.26,
        "NOC": 732.33,
    }
    expected_returns = np.array([0.22, 0.20, 0.25, 0.105, 0.115])

    tickers = list(holdings_usd.keys())
    total_value = sum(holdings_usd.values())
    weights = np.array(list(holdings_usd.values())) / total_value

    weekly_returns = fetch_usd_weekly_returns(tickers)
    cov_matrix = weekly_returns.cov() * 52
    corr_matrix = weekly_returns.corr()

    port_vol, top_mode_share = run_pca_diagnostics(cov_matrix.values, corr_matrix.values, weights)
    opt_weights = optimize_max_sharpe(expected_returns, cov_matrix.values, weights)

    print("\n--- PORTFOLIO DIAGNOSTICS (USD-ADJUSTED) ---")
    for ticker, w in zip(tickers, weights):
        print(f"{ticker:<10}: {w*100:5.1f}%")
    print(f"\nAnnualized Portfolio Volatility : {port_vol*100:.2f}%")
    print(f"Top Eigenvalue Variance Share   : {top_mode_share*100:.1f}%")
    print("\nWeekly USD Correlation Matrix:")
    print(corr_matrix.round(2))

    print("\n--- MARKOWITZ MAX-SHARPE OPTIMAL WEIGHTS ---")
    for ticker, w_curr, w_opt in zip(tickers, weights, opt_weights):
        diff_usd = (w_opt - w_curr) * total_value
        print(f"{ticker:<10}: Current {w_curr*100:5.1f}% -> Optimal {w_opt*100:5.1f}% ({diff_usd:+.0f} USD)")


if __name__ == "__main__":
    main()