"""Trading strategy simulation utilities."""

import numpy as np
import pandas as pd

from .backtesting import create_naive_persistence_baseline


def annualized_return(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Calculate annualized return from periodic log returns."""
    return np.exp(returns.mean() * periods_per_year) - 1


def annualized_volatility(
    returns: pd.Series,
    periods_per_year: int = 12,
) -> float:
    """Calculate annualized volatility."""
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Calculate a simple return-to-volatility Sharpe-like ratio."""
    vol = annualized_volatility(returns, periods_per_year)
    return annualized_return(returns, periods_per_year) / vol if vol > 0 else np.nan


def max_drawdown(equity_curve: pd.Series) -> float:
    """Calculate maximum drawdown from an equity curve."""
    return ((equity_curve / equity_curve.cummax()) - 1).min()


def simulate_strategy(
    best_backtest: pd.DataFrame,
    best_model_name: str,
    df_model: pd.DataFrame,
    train_size: int,
    target_col: str,
    transaction_cost: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate best-model, naive-persistence, and buy-and-hold returns."""
    strat = best_backtest.copy().sort_values("date").reset_index(drop=True)
    strat["actual_ret"] = strat["actual"]

    is_classifier_prediction = set(strat["predicted"].unique()).issubset({0, 1})
    if is_classifier_prediction:
        strat["model_signal"] = np.where(strat["predicted"] == 1, 1, -1)
    else:
        strat["model_signal"] = np.where(
            strat["predicted"] > 0,
            1,
            np.where(strat["predicted"] < 0, -1, 0),
        )

    naive_bt = create_naive_persistence_baseline(
        df_model,
        train_size=train_size,
        target_col=target_col,
    )
    strat = strat.merge(
        naive_bt[["date", "predicted"]].rename(
            columns={"predicted": "naive_predicted"}
        ),
        on="date",
        how="left",
    )
    if strat["naive_predicted"].isna().any():
        raise ValueError("Naive persistence predictions are missing dates.")

    strat["naive_signal"] = np.where(
        strat["naive_predicted"] > 0,
        1,
        np.where(strat["naive_predicted"] < 0, -1, 0),
    )
    strat["model_trade"] = strat["model_signal"].diff().abs().fillna(
        strat["model_signal"].abs()
    )
    strat["naive_trade"] = strat["naive_signal"].diff().abs().fillna(
        strat["naive_signal"].abs()
    )
    strat["model_net_ret"] = (
        strat["model_signal"] * strat["actual_ret"]
        - strat["model_trade"] * transaction_cost
    )
    strat["naive_net_ret"] = (
        strat["naive_signal"] * strat["actual_ret"]
        - strat["naive_trade"] * transaction_cost
    )
    strat["bah_ret"] = strat["actual_ret"]
    strat["model_eq"] = np.exp(strat["model_net_ret"].cumsum())
    strat["naive_eq"] = np.exp(strat["naive_net_ret"].cumsum())
    strat["bah_eq"] = np.exp(strat["bah_ret"].cumsum())

    performance = pd.DataFrame(
        [
            {
                "Strategy": f"{best_model_name} Signal (net TC)",
                "Ann. Return": annualized_return(strat["model_net_ret"]),
                "Ann. Vol": annualized_volatility(strat["model_net_ret"]),
                "Sharpe": sharpe_ratio(strat["model_net_ret"]),
                "Max DD": max_drawdown(strat["model_eq"]),
                "Trades": (strat["model_trade"] > 0).sum(),
            },
            {
                "Strategy": "Naive Persistence Signal (net TC)",
                "Ann. Return": annualized_return(strat["naive_net_ret"]),
                "Ann. Vol": annualized_volatility(strat["naive_net_ret"]),
                "Sharpe": sharpe_ratio(strat["naive_net_ret"]),
                "Max DD": max_drawdown(strat["naive_eq"]),
                "Trades": (strat["naive_trade"] > 0).sum(),
            },
            {
                "Strategy": "Buy and Hold",
                "Ann. Return": annualized_return(strat["bah_ret"]),
                "Ann. Vol": annualized_volatility(strat["bah_ret"]),
                "Sharpe": sharpe_ratio(strat["bah_ret"]),
                "Max DD": max_drawdown(strat["bah_eq"]),
                "Trades": 1,
            },
        ]
    )
    return strat, performance
