"""
Value Investing Workbench - Standalone Streamlit App
Versao para deploy no Streamlit Cloud (sem backend separado)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from datetime import date
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import yfinance as yf
from scipy.stats import rankdata

# Page configuration
st.set_page_config(
    page_title="Value Investing Workbench",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        background: linear-gradient(90deg, #1E88E5, #43A047);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ==================== DATA LOADING ====================

# Data paths
DATA_PATH_PARQUET = Path(__file__).parent / "pipeline/output/app_data.parquet"
DATA_PATH_CSV = Path(__file__).parent / "pipeline/output/app_data.csv"

ESSENTIAL_COLUMNS = [
    'Security', 'Data', 'price', 'Setor NAICS\nult disponiv',
    'GPA', 'BM', 'EY', 'gROC',
    'F_Score', 'O_Score', 'M_Score',
    'Sloan_Accrual', 'Cash_Earnings_Ratio', 'Earnings_Quality_Flag'
]

RANKING_INDICATORS = {
    'Valor': ['GPA', 'BM', 'EY', 'gROC'],
    'Qualidade Financeira': ['F_Score', 'Safety_Score', 'Accounting_Quality'],
    'Qualidade dos Lucros': ['Accrual_Quality', 'Cash_Earnings_Ratio', 'Earnings_Reliability']
}

SOURCE_TO_TRANSFORMED = {
    'O_Score': 'Safety_Score',
    'M_Score': 'Accounting_Quality',
    'Sloan_Accrual': 'Accrual_Quality',
    'Earnings_Quality_Flag': 'Earnings_Reliability'
}

INDICATORS_INFO = {
    'GPA': {'name': 'Gross Profitability to Assets', 'category': 'Valor',
            'formula': 'Lucro Bruto / Ativos Totais', 'reference': 'Novy-Marx (2013)'},
    'BM': {'name': 'Book-to-Market', 'category': 'Valor',
           'formula': 'Book Value / Market Cap', 'reference': 'Fama-French (1992)'},
    'EY': {'name': 'Earnings Yield', 'category': 'Valor',
           'formula': 'EBIT / TEV', 'reference': 'Greenblatt (2006)'},
    'gROC': {'name': 'Greenblatt Return on Capital', 'category': 'Valor',
             'formula': 'EBIT / (PPE + Capital de Giro)', 'reference': 'Greenblatt (2006)'},
    'F_Score': {'name': 'Piotroski F-Score', 'category': 'Qualidade Financeira',
                'formula': 'Soma de 9 sinais binarios (0-9)', 'reference': 'Piotroski (2000)'},
    'Safety_Score': {'name': 'Score de Seguranca', 'category': 'Qualidade Financeira',
                     'formula': '-O_Score (menor risco de falencia)', 'reference': 'Ohlson (1980)'},
    'Accounting_Quality': {'name': 'Qualidade Contabil', 'category': 'Qualidade Financeira',
                           'formula': '-M_Score (menor manipulacao)', 'reference': 'Beneish (1999)'},
    'Accrual_Quality': {'name': 'Qualidade de Accruals', 'category': 'Qualidade dos Lucros',
                        'formula': '-|Sloan Accrual|', 'reference': 'Sloan (1996)'},
    'Cash_Earnings_Ratio': {'name': 'Cobertura de Caixa', 'category': 'Qualidade dos Lucros',
                            'formula': 'FCO / Lucro Liquido', 'reference': '-'},
    'Earnings_Reliability': {'name': 'Confiabilidade dos Lucros', 'category': 'Qualidade dos Lucros',
                             'formula': '2 - Earnings_Quality_Flag', 'reference': '-'}
}


@st.cache_data(ttl=3600)
def load_data() -> pd.DataFrame:
    """Load data from parquet or CSV with caching."""
    if DATA_PATH_PARQUET.exists():
        df = pd.read_parquet(DATA_PATH_PARQUET)
    elif DATA_PATH_CSV.exists():
        df = pd.read_csv(DATA_PATH_CSV)
    else:
        st.error(f"Arquivo de dados nao encontrado em: {DATA_PATH_PARQUET} ou {DATA_PATH_CSV}")
        return pd.DataFrame()

    # Filter to essential columns if they exist
    existing_cols = [c for c in ESSENTIAL_COLUMNS if c in df.columns]
    df = df[existing_cols]

    df['Data'] = pd.to_datetime(df['Data'], errors='coerce')
    df = df.dropna(subset=['Data'])

    # Convert float64 to float32 for memory savings
    float_cols = df.select_dtypes(include=['float64']).columns
    df[float_cols] = df[float_cols].astype('float32')

    return df


def add_transformed_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add transformed indicators for 'lower is better' metrics."""
    if 'O_Score' in df.columns:
        df['Safety_Score'] = -df['O_Score'].values
    if 'M_Score' in df.columns:
        df['Accounting_Quality'] = -df['M_Score'].values
    if 'Sloan_Accrual' in df.columns:
        df['Accrual_Quality'] = -np.abs(df['Sloan_Accrual'].values)
    if 'Earnings_Quality_Flag' in df.columns:
        df['Earnings_Reliability'] = 2 - df['Earnings_Quality_Flag'].values
    return df


def get_available_indicators(df: pd.DataFrame) -> List[str]:
    """Get list of available indicators."""
    available = []
    for category, indicators in RANKING_INDICATORS.items():
        for ind in indicators:
            if ind in SOURCE_TO_TRANSFORMED.values():
                source_col = [k for k, v in SOURCE_TO_TRANSFORMED.items() if v == ind][0]
                if source_col in df.columns:
                    available.append(ind)
            elif ind in df.columns:
                available.append(ind)
    return available


# ==================== RANKING SERVICES ====================

def rank_by_date_numpy(values: np.ndarray, date_indices: np.ndarray, ascending: bool = False) -> np.ndarray:
    """Rank values within each date group using NumPy."""
    n = len(values)
    ranks = np.zeros(n, dtype=np.float32)
    unique_dates = np.unique(date_indices)

    for date_idx in unique_dates:
        mask = date_indices == date_idx
        date_values = values[mask]
        valid_mask = ~np.isnan(date_values)

        if valid_mask.sum() == 0:
            ranks[mask] = len(date_values)
            continue

        if ascending:
            date_ranks = rankdata(date_values, method='max', nan_policy='omit')
        else:
            date_ranks = rankdata(-date_values, method='max', nan_policy='omit')

        date_ranks[~valid_mask] = len(date_values)
        ranks[mask] = date_ranks

    return ranks


def normalize_by_date_numpy(values: np.ndarray, date_indices: np.ndarray) -> np.ndarray:
    """Min-max normalize values within each date group."""
    n = len(values)
    normalized = np.zeros(n, dtype=np.float32)
    unique_dates = np.unique(date_indices)

    for date_idx in unique_dates:
        mask = date_indices == date_idx
        date_values = values[mask]
        valid_mask = ~np.isnan(date_values)

        if valid_mask.sum() == 0:
            normalized[mask] = 0
            continue

        valid_values = date_values[valid_mask]
        min_val = valid_values.min()
        max_val = valid_values.max()

        if max_val - min_val > 0:
            norm_values = (date_values - min_val) / (max_val - min_val)
        else:
            norm_values = np.ones_like(date_values, dtype=np.float32)

        norm_values[~valid_mask] = 0
        normalized[mask] = norm_values

    return normalized


def simple_ranking(df: pd.DataFrame, indicators: List[str]) -> pd.DataFrame:
    """Simple ranking: sum of individual ranks."""
    df = df.sort_values(['Data', 'Security']).reset_index(drop=True)
    date_indices = pd.factorize(df['Data'])[0]
    rank_sum = np.zeros(len(df), dtype=np.float32)

    for indicator in indicators:
        values = df[indicator].values.astype(np.float32)
        for date_idx in np.unique(date_indices):
            mask = date_indices == date_idx
            date_vals = values[mask]
            valid_vals = date_vals[~np.isnan(date_vals)]
            if len(valid_vals) > 0:
                min_val = valid_vals.min()
                values[mask & np.isnan(values)] = min_val

        ranks = rank_by_date_numpy(values, date_indices, ascending=False)
        rank_sum += ranks

    df['combined_score'] = rank_sum
    df['final_rank'] = rank_by_date_numpy(rank_sum, date_indices, ascending=True)
    return df


def distance_ranking(df: pd.DataFrame, indicators: List[str], pnorm: float = 1) -> pd.DataFrame:
    """Distance ranking: rank by distance to ideal point."""
    df = df.sort_values(['Data', 'Security']).reset_index(drop=True)
    date_indices = pd.factorize(df['Data'])[0]
    n_indicators = len(indicators)
    n_rows = len(df)
    normalized_matrix = np.zeros((n_rows, n_indicators), dtype=np.float32)

    for i, indicator in enumerate(indicators):
        values = df[indicator].values.astype(np.float32)
        for date_idx in np.unique(date_indices):
            mask = date_indices == date_idx
            date_vals = values[mask]
            valid_vals = date_vals[~np.isnan(date_vals)]
            if len(valid_vals) > 0:
                min_val = valid_vals.min()
                values[mask & np.isnan(values)] = min_val
        normalized_matrix[:, i] = normalize_by_date_numpy(values, date_indices)

    ideal = np.ones(n_indicators, dtype=np.float32)
    if pnorm == np.inf:
        distances = np.max(np.abs(ideal - normalized_matrix), axis=1)
    else:
        distances = np.linalg.norm(ideal - normalized_matrix, ord=pnorm, axis=1)

    df['distance_to_ideal'] = distances
    df['final_rank'] = rank_by_date_numpy(distances, date_indices, ascending=True)
    return df


# ==================== PORTFOLIO SERVICES ====================

def get_rebalance_dates(dates: np.ndarray, start: date, end: date, freq: str = 'Y') -> List[pd.Timestamp]:
    """Get rebalance dates based on frequency."""
    dates = pd.DatetimeIndex(dates).sort_values()
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    if len(dates) == 0:
        return []

    if freq == 'M':
        groups = dates.to_series().groupby([dates.year, dates.month])
    elif freq == 'Q':
        groups = dates.to_series().groupby([dates.year, dates.quarter])
    else:
        groups = dates.to_series().groupby(dates.year)

    rebalance_dates = []
    for _, period_dates in groups:
        rebalance_dates.append(period_dates.iloc[0])
    return rebalance_dates


def build_portfolio(ranked_df: pd.DataFrame, start_date: date, end_date: date,
                   top_k: int = 5, rebalance_freq: str = 'Y') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build portfolio with periodic rebalancing."""
    all_dates = ranked_df['Data'].unique()
    rebalance_dates = get_rebalance_dates(all_dates, start_date, end_date, rebalance_freq)

    if len(rebalance_dates) < 2:
        return pd.DataFrame(), pd.DataFrame()

    price_pivot = ranked_df.pivot_table(index='Data', columns='Security', values='price', aggfunc='first').sort_index()
    all_weights = []
    all_selections = []

    for i in range(len(rebalance_dates) - 1):
        reb_start = rebalance_dates[i]
        reb_end = rebalance_dates[i + 1]

        date_df = ranked_df[ranked_df['Data'] == reb_start].copy()
        if len(date_df) == 0:
            continue
        top_stocks = date_df.nsmallest(top_k, 'final_rank')['Security'].tolist()
        top_ranks = dict(zip(date_df['Security'], date_df['final_rank']))

        if not top_stocks:
            continue

        all_selections.append({
            'date': reb_start.strftime('%Y-%m-%d'),
            'stocks': top_stocks,
            'ranks': {s: int(top_ranks.get(s, 0)) for s in top_stocks}
        })

        available_stocks = [s for s in top_stocks if s in price_pivot.columns]
        if not available_stocks:
            continue

        mask = (price_pivot.index >= reb_start) & (price_pivot.index <= reb_end)
        period_prices = price_pivot.loc[mask, available_stocks].copy()

        if len(period_prices) == 0:
            continue

        first_prices = period_prices.iloc[0]
        normalized = period_prices.div(first_prices)
        n_assets = len(available_stocks)
        initial_weight = 1.0 / n_assets
        weights = normalized.mul(initial_weight)
        weights = weights.div(weights.sum(axis=1), axis=0).fillna(0)
        all_weights.append(weights)

    if not all_weights:
        return pd.DataFrame(), pd.DataFrame()

    combined_weights = pd.concat(all_weights)
    combined_weights = combined_weights[~combined_weights.index.duplicated(keep='last')]
    selections_df = pd.DataFrame(all_selections)

    return combined_weights, selections_df


def calculate_portfolio_returns(weights: pd.DataFrame, prices: pd.DataFrame) -> pd.Series:
    """Calculate portfolio returns."""
    common_dates = weights.index.intersection(prices.index)
    common_cols = weights.columns.intersection(prices.columns)
    weights = weights.loc[common_dates, common_cols]
    prices = prices.loc[common_dates, common_cols]

    daily_returns = prices.pct_change().fillna(0)
    portfolio_returns = (daily_returns * weights).sum(axis=1)
    log_returns = np.log1p(portfolio_returns)
    cumulative = np.exp(log_returns.cumsum())
    return cumulative


def calculate_portfolio_stats(returns: pd.Series, rf_annual: float = 0.0) -> Dict:
    """Calculate portfolio statistics."""
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(returns) < 2:
        return {}

    log_ret = np.log1p(returns)
    daily_vol = returns.std()

    rf_daily = (1 + rf_annual) ** (1/252) - 1
    excess_returns = returns - rf_daily
    downside_diff = np.minimum(excess_returns, 0)
    downside_deviation = np.sqrt((downside_diff ** 2).mean())

    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    dd_periods = drawdown < 0
    if dd_periods.any():
        groups = (dd_periods != dd_periods.shift()).cumsum()
        dd_lengths = dd_periods.groupby(groups).cumcount()
        max_dd_length = dd_lengths.max()
    else:
        max_dd_length = 0

    annual_return = np.expm1(log_ret.mean() * 252)
    annual_vol = daily_vol * np.sqrt(252)
    annual_downside_dev = downside_deviation * np.sqrt(252)
    excess_annual = annual_return - rf_annual

    sharpe = excess_annual / annual_vol if annual_vol > 0 else 0
    sortino = excess_annual / annual_downside_dev if annual_downside_dev > 0 else 0
    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0

    return {
        'annual_return': float(annual_return),
        'annual_volatility': float(annual_vol),
        'max_drawdown': float(max_drawdown),
        'max_dd_days': int(max_dd_length),
        'sharpe_ratio': float(sharpe),
        'sortino_ratio': float(sortino),
        'calmar_ratio': float(calmar)
    }


# ==================== BENCHMARK SERVICES ====================

@st.cache_data(ttl=3600)
def fetch_yahoo_data(ticker: str, start_str: str, end_str: str) -> Optional[pd.Series]:
    """Fetch data from Yahoo Finance with caching."""
    try:
        data = yf.download(ticker, start=start_str, end=end_str, progress=False, auto_adjust=True)
        if data is None or len(data) == 0:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            close = data['Close']
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            close = data['Close']
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        if isinstance(close.index, pd.MultiIndex):
            close.index = close.index.get_level_values(0)
        return close.dropna()
    except Exception as e:
        return None


def fetch_all_benchmarks(start: date, end: date) -> Dict[str, pd.Series]:
    """Fetch all benchmark data."""
    benchmarks = {}
    start_str, end_str = str(start), str(end)

    # USD/BRL
    usdbrl = fetch_yahoo_data('USDBRL=X', start_str, end_str)
    if usdbrl is not None:
        usdbrl = usdbrl.ffill().bfill()

    # Ibovespa
    ibov = fetch_yahoo_data('^BVSP', start_str, end_str)
    if ibov is not None and len(ibov) > 0:
        benchmarks['Ibovespa'] = ibov / ibov.iloc[0]

    # S&P 500 in BRL
    if usdbrl is not None:
        sp500 = fetch_yahoo_data('^GSPC', start_str, end_str)
        if sp500 is not None and len(sp500) > 0:
            common_idx = sp500.index.intersection(usdbrl.index)
            if len(common_idx) > 0:
                sp500_brl = sp500.loc[common_idx] * usdbrl.loc[common_idx]
                benchmarks['S&P 500 (BRL)'] = sp500_brl / sp500_brl.iloc[0]

    # Bitcoin in BRL
    if usdbrl is not None:
        btc = fetch_yahoo_data('BTC-USD', start_str, end_str)
        if btc is not None and len(btc) > 0:
            common_idx = btc.index.intersection(usdbrl.index)
            if len(common_idx) > 0:
                btc_brl = btc.loc[common_idx] * usdbrl.loc[common_idx]
                benchmarks['Bitcoin (BRL)'] = btc_brl / btc_brl.iloc[0]

    # CDI approximation
    dates = pd.date_range(start=start, end=end, freq='B')
    daily_rate = (1 + 0.13) ** (1/252) - 1
    values = (1 + daily_rate) ** np.arange(len(dates))
    benchmarks['CDI (aprox)'] = pd.Series(values, index=dates)

    return benchmarks


def calculate_benchmark_stats(series: pd.Series, rf_annual: float = 0.0) -> Dict:
    """Calculate statistics for a benchmark series."""
    if series is None or len(series) < 2:
        return {}
    returns = series.pct_change().dropna()
    if len(returns) == 0:
        return {}

    log_ret = np.log1p(returns)
    daily_vol = returns.std()

    rf_daily = (1 + rf_annual) ** (1/252) - 1
    excess_returns = returns - rf_daily
    downside_diff = np.minimum(excess_returns, 0)
    downside_deviation = np.sqrt((downside_diff ** 2).mean())

    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    annual_return = np.expm1(log_ret.mean() * 252)
    annual_vol = daily_vol * np.sqrt(252)
    annual_downside_dev = downside_deviation * np.sqrt(252)
    excess_annual = annual_return - rf_annual

    sharpe = excess_annual / annual_vol if annual_vol > 0 else 0
    sortino = excess_annual / annual_downside_dev if annual_downside_dev > 0 else 0
    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0

    def safe_float(x):
        return float(x) if not (np.isnan(x) or np.isinf(x)) else 0

    return {
        'annual_return': safe_float(annual_return),
        'annual_volatility': safe_float(annual_vol),
        'max_drawdown': safe_float(max_drawdown),
        'sharpe_ratio': safe_float(sharpe),
        'sortino_ratio': safe_float(sortino),
        'calmar_ratio': safe_float(calmar),
        'total_return': safe_float(series.iloc[-1] - 1)
    }


# ==================== ANALYSIS ENGINE ====================

def run_analysis(df: pd.DataFrame, config: Dict) -> Dict:
    """Run the complete analysis pipeline."""
    # Filter by sectors
    if config.get('selected_sectors'):
        df = df[df['Setor NAICS\nult disponiv'].isin(config['selected_sectors'])]

    # Add transformed indicators
    df = add_transformed_indicators(df)

    # Apply ranking
    indicators = config['selected_indicators']
    if config['methodology'] == 'Simple Ranking':
        df = simple_ranking(df, indicators)
    else:
        pnorm = config.get('pnorm', 1)
        if pnorm > 1e9:
            pnorm = np.inf
        df = distance_ranking(df, indicators, pnorm)

    # Build portfolio
    start_date = pd.to_datetime(config['start_date']).date()
    end_date = pd.to_datetime(config['end_date']).date()

    weights_df, selections_df = build_portfolio(
        df, start_date, end_date,
        top_k=config['top_k'],
        rebalance_freq=config['rebalance_freq']
    )

    if weights_df.empty:
        return {'success': False, 'message': 'Nao foi possivel construir o portfolio'}

    # Calculate returns
    price_pivot = df.pivot_table(index='Data', columns='Security', values='price', aggfunc='first')
    cumulative = calculate_portfolio_returns(weights_df, price_pivot)
    daily_returns = cumulative.pct_change().dropna()
    stats = calculate_portfolio_stats(daily_returns)

    # Get current holdings
    if len(weights_df) > 0:
        last_weights = weights_df.iloc[-1]
        current_holdings = last_weights[last_weights > 0].to_dict()
    else:
        current_holdings = {}

    # Stock analysis
    all_stocks = set()
    stock_selection_count = {}
    selections_history = []

    for _, row in selections_df.iterrows():
        stocks = row['stocks']
        all_stocks.update(stocks)
        for s in stocks:
            stock_selection_count[s] = stock_selection_count.get(s, 0) + 1
        selections_history.append({
            'date': row['date'],
            'stocks': stocks,
            'ranks': row['ranks']
        })

    # Calculate per-stock metrics
    stock_analysis = []
    total_periods = len(selections_df)

    for ticker in sorted(stock_selection_count.keys(), key=lambda x: -stock_selection_count[x])[:20]:
        ticker_data = df[df['Security'] == ticker].sort_values('Data')
        if len(ticker_data) < 2:
            continue

        prices = ticker_data['price'].dropna()
        if len(prices) < 2:
            continue

        returns = prices.pct_change().dropna()
        log_ret = np.log1p(returns)

        annual_return = np.expm1(log_ret.mean() * 252)
        volatility = returns.std() * np.sqrt(252)
        total_return = (prices.iloc[-1] / prices.iloc[0] - 1) * 100
        sharpe = annual_return / volatility if volatility > 0 else 0

        avg_rank = ticker_data['final_rank'].mean()

        stock_analysis.append({
            'ticker': ticker,
            'selection_count': stock_selection_count[ticker],
            'selection_pct': round(stock_selection_count[ticker] / total_periods * 100, 1),
            'avg_rank': round(avg_rank, 1),
            'avg_return': round(annual_return * 100, 2),
            'total_return': round(total_return, 2),
            'volatility': round(volatility * 100, 2),
            'sharpe': round(sharpe, 2)
        })

    # Weights history
    weights_dict = {}
    for date_idx in weights_df.index:
        date_str = date_idx.strftime('%Y-%m-%d')
        row = weights_df.loc[date_idx]
        weights_dict[date_str] = {col: float(val) for col, val in row.items() if val > 0}

    return {
        'success': True,
        'performance': cumulative.to_dict(),
        'stats': stats,
        'current_holdings': current_holdings,
        'stock_analysis': stock_analysis,
        'selections_history': selections_history,
        'selection_summary': {
            'total_unique_stocks': len(all_stocks),
            'total_periods': total_periods,
            'stocks_per_period': config['top_k'],
            'top_20_analyzed': len(stock_analysis)
        },
        'weights': weights_dict
    }


# ==================== UTILITY FUNCTIONS ====================

def format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"

def format_ratio(value: float) -> str:
    return f"{value:.2f}"


# ==================== MAIN APP ====================

def main():
    st.markdown('<h1 class="main-header">Value Investing Workbench</h1>', unsafe_allow_html=True)

    # Load data
    with st.spinner('Carregando dados...'):
        df = load_data()

    if df.empty:
        st.error("Erro ao carregar dados. Verifique se o arquivo existe.")
        return

    # Sidebar info
    st.sidebar.header("Dados Carregados")
    st.sidebar.metric("Registros", f"{len(df):,}")
    st.sidebar.metric("Ativos", f"{df['Security'].nunique():,}")
    date_range = f"{df['Data'].min().strftime('%Y-%m-%d')} a {df['Data'].max().strftime('%Y-%m-%d')}"
    st.sidebar.caption(f"Periodo: {date_range}")

    # Initialize session state
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None

    # Main Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Configuracao", "Performance", "Benchmarks", "Analise de Acoes"])

    # TAB 1: CONFIGURATION
    with tab1:
        st.header("Configuracao da Estrategia")

        available_indicators = get_available_indicators(df)
        sectors = df['Setor NAICS\nult disponiv'].dropna().unique().tolist()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1. Metodologia de Ranking")
            methodology = st.selectbox(
                'Metodo de Ranking',
                ['Simple Ranking', 'Distance Ranking']
            )

            if methodology == 'Distance Ranking':
                pnorm_option = st.selectbox(
                    'Norma de Distancia',
                    ['Manhattan (L1)', 'Euclidiana (L2)', 'Maximo (L-inf)']
                )
                pnorm_map = {'Manhattan (L1)': 1, 'Euclidiana (L2)': 2, 'Maximo (L-inf)': 1e10}
                pnorm = pnorm_map[pnorm_option]
            else:
                pnorm = 1

            st.markdown("---")
            st.subheader("2. Filtro por Setor")
            selected_sectors = st.multiselect('Setores', options=sectors, default=sectors)

        with col2:
            st.subheader("3. Indicadores")
            with st.expander("Guia de Indicadores"):
                for ind, info in INDICATORS_INFO.items():
                    if ind in available_indicators:
                        st.markdown(f"**{ind}**: {info['name']}")
                        st.caption(f"{info['formula']} - {info['reference']}")

            default_ind = [i for i in ['EY', 'gROC', 'F_Score'] if i in available_indicators]
            selected_indicators = st.multiselect('Indicadores', options=available_indicators, default=default_ind)

            st.markdown("---")
            st.subheader("4. Portfolio")
            col_a, col_b = st.columns(2)
            with col_a:
                start_date = st.date_input('Data Inicial', value=date(2000, 1, 1),
                                          min_value=date(1990, 1, 1), max_value=date(2030, 12, 31))
                top_k = st.number_input('Top K Acoes', min_value=1, max_value=30, value=5)
            with col_b:
                end_date = st.date_input('Data Final', value=date(2024, 1, 1),
                                        min_value=date(1990, 1, 1), max_value=date(2030, 12, 31))
                rebalance_freq = st.selectbox('Rebalanceamento', ['Y', 'Q', 'M'],
                                             format_func=lambda x: {'Y': 'Anual', 'Q': 'Trimestral', 'M': 'Mensal'}[x])

        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            run_btn = st.button("EXECUTAR ANALISE", type="primary", use_container_width=True)

        if run_btn:
            if not selected_indicators:
                st.error("Selecione pelo menos um indicador!")
            else:
                with st.spinner('Processando analise...'):
                    config = {
                        'methodology': methodology,
                        'pnorm': pnorm,
                        'selected_sectors': selected_sectors,
                        'selected_indicators': selected_indicators,
                        'start_date': str(start_date),
                        'end_date': str(end_date),
                        'top_k': top_k,
                        'rebalance_freq': rebalance_freq
                    }
                    result = run_analysis(df.copy(), config)
                    if result.get('success'):
                        st.session_state.analysis_results = result
                        st.session_state.config = config
                        st.success("Analise concluida!")
                    else:
                        st.error(result.get('message', 'Erro desconhecido'))

    # TAB 2: PERFORMANCE
    with tab2:
        st.header("Performance & Estatisticas")
        if st.session_state.analysis_results is None:
            st.info("Execute uma analise primeiro.")
        else:
            results = st.session_state.analysis_results
            performance = pd.Series(results['performance'])
            performance.index = pd.to_datetime(performance.index)
            stats = results['stats']

            cols = st.columns(7)
            metrics = [('annual_return', 'Ret. Anual', format_pct),
                      ('annual_volatility', 'Volatilidade', format_pct),
                      ('max_drawdown', 'Max DD', format_pct),
                      ('max_dd_days', 'DD Dias', str),
                      ('sharpe_ratio', 'Sharpe', format_ratio),
                      ('sortino_ratio', 'Sortino', format_ratio),
                      ('calmar_ratio', 'Calmar', format_ratio)]
            for i, (key, label, fmt) in enumerate(metrics):
                cols[i].metric(label, fmt(stats.get(key, 0)))

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=performance.index, y=performance.values, mode='lines',
                                    line=dict(color='#1E88E5', width=2)))
            fig.update_layout(yaxis_type='log', yaxis_title='Valor (log)', template='plotly_white', height=400)
            st.plotly_chart(fig, use_container_width=True)

    # TAB 3: BENCHMARKS
    with tab3:
        st.header("Comparativo com Benchmarks")
        if st.session_state.analysis_results is None:
            st.info("Execute uma analise primeiro.")
        else:
            results = st.session_state.analysis_results
            config = st.session_state.get('config', {})
            portfolio = pd.Series(results['performance'])
            portfolio.index = pd.to_datetime(portfolio.index)

            with st.spinner('Buscando benchmarks...'):
                start = pd.to_datetime(config.get('start_date', '2000-01-01')).date()
                end = pd.to_datetime(config.get('end_date', '2024-01-01')).date()
                benchmarks = fetch_all_benchmarks(start, end)

            comparison_df = portfolio.to_frame('Estrategia')
            bench_stats = {}
            for name, series in benchmarks.items():
                series = series.reindex(comparison_df.index)
                comparison_df[name] = series
                bench_stats[name] = calculate_benchmark_stats(series.dropna())

            fig = go.Figure()
            colors = ['#1E88E5', '#43A047', '#FDD835', '#E53935', '#8E24AA']
            for i, col in enumerate(comparison_df.columns):
                fig.add_trace(go.Scatter(x=comparison_df.index, y=comparison_df[col], mode='lines',
                                        name=col, line=dict(color=colors[i % len(colors)], width=2 if col == 'Estrategia' else 1.5)))
            fig.update_layout(yaxis_type='log', yaxis_title='Valor (log)', template='plotly_white', height=500,
                             legend=dict(orientation='h', yanchor='bottom', y=1.02))
            st.plotly_chart(fig, use_container_width=True)

            # Stats table
            all_stats = {'Estrategia': results['stats']}
            all_stats.update(bench_stats)
            stats_df = pd.DataFrame(all_stats).T
            stats_df = stats_df.rename(columns={'annual_return': 'Ret. Anual', 'annual_volatility': 'Vol.',
                                                'max_drawdown': 'Max DD', 'sharpe_ratio': 'Sharpe',
                                                'sortino_ratio': 'Sortino', 'calmar_ratio': 'Calmar'})
            st.dataframe(stats_df, use_container_width=True)

    # TAB 4: STOCK ANALYSIS
    with tab4:
        st.header("Analise das Acoes")
        if st.session_state.analysis_results is None:
            st.info("Execute uma analise primeiro.")
        else:
            results = st.session_state.analysis_results
            stock_analysis = results.get('stock_analysis', [])
            summary = results.get('selection_summary', {})

            col1, col2, col3 = st.columns(3)
            col1.metric("Acoes Unicas", summary.get('total_unique_stocks', 0))
            col2.metric("Periodos", summary.get('total_periods', 0))
            col3.metric("Acoes/Periodo", summary.get('stocks_per_period', 0))

            if stock_analysis:
                df_stocks = pd.DataFrame(stock_analysis)
                st.dataframe(df_stocks, use_container_width=True, hide_index=True)

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=[s['total_return'] for s in stock_analysis],
                    y=[s['sharpe'] for s in stock_analysis],
                    mode='markers+text',
                    text=[s['ticker'] for s in stock_analysis],
                    textposition='top center',
                    marker=dict(size=[max(s['selection_count'] * 4, 12) for s in stock_analysis],
                               color=[s['selection_count'] for s in stock_analysis],
                               colorscale='Rainbow', showscale=True)
                ))
                fig.update_layout(xaxis_title='Retorno Total (%)', yaxis_title='Sharpe', template='plotly_white', height=500)
                st.plotly_chart(fig, use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown("<div style='text-align: center;'><b>Value Investing Workbench</b> - Deploy Streamlit Cloud</div>",
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
