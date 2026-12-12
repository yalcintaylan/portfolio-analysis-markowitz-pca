import os
import numpy as np
import matplotlib.pyplot as plt
from src.portfolio_analysis import (
    fetch_usd_weekly_returns,
    optimize_max_sharpe,
)


def plot_correlation_heatmap(corr_matrix, tickers: list[str], save_path: str) -> None:
    """Plots and saves an annotated weekly USD correlation heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)

    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, fontsize=11, fontweight="bold")
    ax.set_yticklabels(tickers, fontsize=11, fontweight="bold")

    for i in range(len(tickers)):
        for j in range(len(tickers)):
            val = corr_matrix.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=11)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (Weekly USD)", fontsize=10)
    ax.set_title("Multi-Currency Portfolio Correlation Matrix", fontsize=13, fontweight="bold", pad=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_efficient_frontier(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    curr_weights: np.ndarray,
    opt_weights: np.ndarray,
    rf_rate: float,
    save_path: str,
    n_samples: int = 5000,
) -> None:
    """Simulates random portfolios to plot the risk-return cloud, current allocation, and Max-Sharpe point."""
    rng = np.random.default_rng(42)
    n_assets = len(expected_returns)

    # Vectorized Dirichlet sampling for random long-only portfolios
    rand_weights = rng.dirichlet(np.ones(n_assets), size=n_samples)
    sim_returns = rand_weights @ expected_returns
    sim_vols = np.sqrt(np.einsum("ij,jk,ik->i", rand_weights, cov_matrix, rand_weights))
    sim_sharpes = (sim_returns - rf_rate) / sim_vols

    # Current & Optimal portfolio coordinates
    curr_ret = float(curr_weights @ expected_returns)
    curr_vol = float(np.sqrt(curr_weights.T @ cov_matrix @ curr_weights))

    opt_ret = float(opt_weights @ expected_returns)
    opt_vol = float(np.sqrt(opt_weights.T @ cov_matrix @ opt_weights))

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        sim_vols * 100,
        sim_returns * 100,
        c=sim_sharpes,
        cmap="viridis",
        alpha=0.55,
        s=14,
        edgecolors="none",
    )

    ax.scatter(curr_vol * 100, curr_ret * 100, color="#d62728", marker="D", s=110, edgecolor="black", zorder=5, label="Current Portfolio")
    ax.scatter(opt_vol * 100, opt_ret * 100, color="#ffd700", marker="*", s=240, edgecolor="black", zorder=6, label="Max-Sharpe Optimal (Constrained)")

    cbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Sharpe Ratio", fontsize=10)

    ax.set_xlabel("Annualized Volatility (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Expected Annualized Return (%)", fontsize=11, fontweight="bold")
    ax.set_title("Markowitz Risk-Return Landscape (USD-Adjusted)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main() -> None:
    os.makedirs("assets", exist_ok=True)

    holdings_usd = {
        "AMD": 3126.78,
        "ASELS.IS": 2600.00,
        "NVDA": 1170.26,
        "SPY": 987.26,
        "NOC": 732.33,
    }
    expected_returns = np.array([0.22, 0.20, 0.25, 0.105, 0.115])
    rf_rate = 0.042

    tickers = list(holdings_usd.keys())
    weights = np.array(list(holdings_usd.values())) / sum(holdings_usd.values())

    weekly_returns = fetch_usd_weekly_returns(tickers)
    cov_matrix = weekly_returns.cov() * 52
    corr_matrix = weekly_returns.corr()
    opt_weights = optimize_max_sharpe(expected_returns, cov_matrix.values, weights, rf_rate=rf_rate)

    plot_correlation_heatmap(corr_matrix, tickers, "assets/correlation_heatmap.png")
    plot_efficient_frontier(
        expected_returns,
        cov_matrix.values,
        weights,
        opt_weights,
        rf_rate,
        "assets/efficient_frontier.png",
    )
    print("Plots saved cleanly to assets/correlation_heatmap.png and assets/efficient_frontier.png")


if __name__ == "__main__":
    main()