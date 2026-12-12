# Multi-Currency Portfolio Analysis: Markowitz Optimization & PCA

A personal quantitative portfolio analytics and optimization engine built in Python. It evaluates cross-border equity holdings across US exchanges (NYSE/NASDAQ) and Borsa Istanbul (BIST) by normalizing currency risk, eliminating asynchronous timezone lag, decomposing systemic risk via Principal Component Analysis (PCA), and solving for constrained Markowitz Maximum-Sharpe allocations.

## Methodology

1. **Unified Currency Numeraire (FX Normalization):**  
   BIST equities (`.IS` tickers) are denominated in Turkish Lira (TRY), where nominal price drift is heavily influenced by domestic inflation and FX depreciation. All TRY-denominated price series are divided by the historical `USD/TRY` (`TRY=X`) exchange rate so every asset is evaluated in real USD terms.
2. **Asynchronous Market-Close Alignment:**  
   Because Borsa Istanbul closes several hours before US equity markets, daily closing prices artificially depress cross-market correlations. Price series are resampled to weekly Friday log-returns (`W-FRI`) to align the return windows cleanly.
3. **Spectral Risk Decomposition (PCA):**  
   Eigenvalue decomposition is applied to the $N \times N$ asset correlation matrix ($\text{Tr}(C) = N$) to isolate orthogonal risk modes. The leading eigenvalue variance share ($\lambda_1 / N$) quantifies how much of the portfolio's correlation structure is driven by a single collective market factor.
4. **Constrained Markowitz Optimization:**  
   Uses Sequential Least Squares Programming (`scipy.optimize.minimize` with `SLSQP`) to maximize the portfolio Sharpe ratio subject to full-investment ($\sum w_i = 1$) and individual position caps ($5\% \le w_i \le 35\%$), paired with forward return priors to prevent historical error maximization.

## Visualizations

### Weekly USD Correlation Matrix
![Correlation Heatmap](assets/correlation_heatmap.png)

### Markowitz Risk-Return Landscape
![Efficient Frontier](assets/efficient_frontier.png)

## Repository Structure

```text
portfolio-analysis-markowitz-pca/
├── assets/
│   ├── correlation_heatmap.png
│   └── efficient_frontier.png
├── src/
│   ├── __init__.py
│   ├── portfolio_analysis.py    # FX normalization, PCA diagnostics & SLSQP optimizer
│   └── visualize_portfolio.py   # Heatmap & Monte Carlo efficient frontier plots
├── requirements.txt
└── README.md

# 1. Clone the repository
git clone [https://github.com/yalcintaylan/portfolio-analysis-markowitz-pca.git](https://github.com/yalcintaylan/portfolio-analysis-markowitz-pca.git)
cd portfolio-analysis-markowitz-pca

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run diagnostics and generate plots
python src/portfolio_analysis.py
python -m src.visualize_portfolio
