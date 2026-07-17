"""
Global Stock Market Analysis using Hidden Markov Models
Streamlit Web Application — AWS Cloud Integrated (EC2 + S3 + DynamoDB)
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from datetime import datetime
import io
import uuid
import boto3
from botocore.exceptions import NoCredentialsError, ClientError

# ── Configuration & UI Setup ──────────────────────────────────────────────────
st.set_page_config(page_title="HMM Market Analysis", layout="wide")

RANDOM_STATE   = 42
AWS_REGION     = "eu-north-1"
S3_BUCKET      = "hmm-stock-analyzer"        # ← change if you named it differently
DYNAMODB_TABLE = "hmm-analysis-logs"

POPULAR_TICKERS = {
    "Nifty 50 (India)": "^NSEI",
    "BSE Sensex (India)": "^BSESN",
    "Reliance Industries": "RELIANCE.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "S&P 500 (US)": "^GSPC",
    "Apple Inc.": "AAPL",
    "NVIDIA": "NVDA",
    "Bitcoin (USD)": "BTC-USD",
    "Gold (Futures)": "GC=F",
    "Custom Ticker...": "CUSTOM"
}

# ── AWS Clients (uses EC2 IAM Role — no hardcoded credentials) ────────────────
@st.cache_resource
def get_aws_clients():
    s3       = boto3.client("s3", region_name=AWS_REGION)
    dynamodb = boto3.resource("dynamodb", region_name=AWS_REGION)
    return s3, dynamodb

def get_state_config(n_states):
    if n_states == 2:
        return ["#2ecc71", "#e74c3c"], ["Bull", "Bear"]
    elif n_states == 3:
        return ["#2ecc71", "#f1c40f", "#e74c3c"], ["Bull", "Sideways", "Bear"]
    elif n_states == 4:
        return ["#196f3d", "#58d68d", "#e67e22", "#c0392b"], ["Strong Bull", "Mild Bull", "Mild Bear", "Strong Bear"]
    elif n_states == 5:
        return ["#196f3d", "#58d68d", "#f1c40f", "#e67e22", "#c0392b"], ["High-Vol Bull", "Steady Bull", "Sideways Chop", "Steady Bear", "High-Vol Bear"]
    else:
        colors = ["#196f3d", "#58d68d", "#3498db", "#f1c40f", "#e67e22", "#e74c3c", "#c0392b"]
        names  = [f"Regime {i+1}" for i in range(n_states)]
        return colors[:n_states], names

# ── AWS Integration Functions ─────────────────────────────────────────────────
def upload_figure_to_s3(fig, ticker: str, chart_name: str) -> str:
    """Saves a matplotlib figure as PNG and uploads it to S3. Returns the S3 URL."""
    try:
        s3, _ = get_aws_clients()
        buf    = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)

        key = f"charts/{ticker}/{chart_name}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.png"
        s3.put_object(Bucket=S3_BUCKET, Key=key, Body=buf, ContentType="image/png")
        url = f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com/{key}"
        return url
    except (NoCredentialsError, ClientError) as e:
        st.warning(f"S3 upload skipped: {e}")
        return ""

def log_analysis_to_dynamodb(ticker: str, regime: str, price: float,
                              streak: int, optimal_k: int, start_date: str, end_date: str):
    """Writes a single analysis record to DynamoDB."""
    try:
        _, dynamodb = get_aws_clients()
        table = dynamodb.Table(DYNAMODB_TABLE)
        table.put_item(Item={
            "analysis_id":  str(uuid.uuid4()),
            "timestamp":    datetime.utcnow().isoformat(),
            "ticker":       ticker,
            "regime":       regime,
            "latest_price": str(round(float(price), 2)),
            "streak_days":  streak,
            "optimal_k":    optimal_k,
            "date_range":   f"{start_date} to {end_date}"
        })
        return True
    except (NoCredentialsError, ClientError) as e:
        st.warning(f"DynamoDB log skipped: {e}")
        return False

def fetch_recent_logs() -> pd.DataFrame:
    """Scans DynamoDB table and returns recent analysis logs."""
    try:
        _, dynamodb = get_aws_clients()
        table    = dynamodb.Table(DYNAMODB_TABLE)
        response = table.scan(Limit=20)
        items    = response.get("Items", [])
        if items:
            df = pd.DataFrame(items)
            if "timestamp" in df.columns:
                df = df.sort_values("timestamp", ascending=False)
            return df
        return pd.DataFrame()
    except (NoCredentialsError, ClientError) as e:
        st.warning(f"Could not fetch logs: {e}")
        return pd.DataFrame()

# ── Core Processing Functions ─────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def fetch_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    raw = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
    if raw.empty:
        return pd.DataFrame()
    df = pd.DataFrame()
    df["Close"]       = raw["Close"].squeeze()
    df["Returns"]     = df["Close"].pct_change()
    df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Volatility"]  = df["Returns"].rolling(10).std()
    df.dropna(inplace=True)
    return df

@st.cache_resource
def auto_optimize_hmm(df: pd.DataFrame, max_states: int = 5):
    X        = df[["Log_Returns", "Volatility"]].values
    best_bic = float("inf")
    best_k   = 3
    best_model  = None
    best_states = None
    for k in range(2, max_states + 1):
        try:
            model = GaussianHMM(n_components=k, covariance_type="full", n_iter=1000, random_state=RANDOM_STATE)
            model.fit(X)
            bic_score = model.bic(X)
            if bic_score < best_bic:
                best_bic    = bic_score
                best_k      = k
                best_model  = model
                best_states = model.predict(X)
        except ValueError:
            pass
    return best_k, best_model, best_states

def label_states(model: GaussianHMM) -> dict:
    mean_returns = model.means_[:, 0]
    sorted_ids   = np.argsort(mean_returns)[::-1]
    return {raw_id: label_idx for label_idx, raw_id in enumerate(sorted_ids)}

# ── Visualization Functions ───────────────────────────────────────────────────
def plot_price_states(df, states, state_map, ticker, colors, names, n_states):
    fig, ax = plt.subplots(figsize=(12, 5))
    mapped  = np.vectorize(state_map.get)(states)
    for i in range(len(df) - 1):
        ax.axvspan(df.index[i], df.index[i + 1], color=colors[mapped[i]], alpha=0.3)
    ax.plot(df.index, df["Close"], color="#1a1a2e", linewidth=1.2)
    ax.set_title(f"{ticker} — Hidden Market States (Viterbi Path)", fontweight="bold")
    ax.set_ylabel("Price")
    patches = [mpatches.Patch(color=colors[i], alpha=0.6, label=names[i]) for i in range(n_states)]
    ax.legend(handles=patches, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig

def plot_state_probabilities(model, df, state_map, ticker, n_states, colors, names):
    X     = df[["Log_Returns", "Volatility"]].values
    probs = model.predict_proba(X)
    fig, ax = plt.subplots(figsize=(12, 3))
    inv_map = {v: k for k, v in state_map.items()}
    for label_idx in range(n_states):
        raw_id = inv_map[label_idx]
        ax.plot(df.index, probs[:, raw_id], color=colors[label_idx], label=names[label_idx], alpha=0.8)
    ax.set_title("State Probabilities (Forward-Backward Inference)", fontweight="bold")
    ax.set_ylabel("Probability")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig

def plot_transition_matrix(model, state_map, n_states, names):
    raw_trans = model.transmat_
    inv_map   = {v: k for k, v in state_map.items()}
    reordered = np.zeros((n_states, n_states))
    for i in range(n_states):
        for j in range(n_states):
            reordered[i, j] = raw_trans[inv_map[i], inv_map[j]]
    labels = names[:n_states]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(reordered, annot=True, fmt=".3f", cmap="YlOrRd",
                xticklabels=labels, yticklabels=labels, vmin=0, vmax=1, ax=ax)
    ax.set_title("State Transition Matrix", fontweight="bold")
    plt.tight_layout()
    return fig

def plot_aic_bic(df, max_states=6):
    X = df[["Log_Returns", "Volatility"]].values
    aic_scores, bic_scores, valid_k = [], [], []
    progress_bar = st.progress(0)
    k_range = list(range(2, max_states + 1))
    for idx, k in enumerate(k_range):
        try:
            m = GaussianHMM(n_components=k, covariance_type="full", random_state=RANDOM_STATE, n_iter=100)
            m.fit(X)
            aic_scores.append(m.aic(X))
            bic_scores.append(m.bic(X))
            valid_k.append(k)
        except ValueError:
            pass
        progress_bar.progress((idx + 1) / len(k_range))
    progress_bar.empty()
    fig, ax = plt.subplots(figsize=(8, 4))
    if valid_k:
        ax.plot(valid_k, aic_scores, label="AIC", marker='o', color="#3498db")
        ax.plot(valid_k, bic_scores, label="BIC", marker='s', color="#e74c3c")
        ax.set_xticks(valid_k)
    ax.set_title("Information Criteria Evaluation (Lower is Better)", fontweight="bold")
    ax.set_xlabel("Number of Hidden States (K)")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)
    return fig

# ── Application Layout ────────────────────────────────────────────────────────
def main():
    st.title("Global Stock Market HMM Analyzer")
    st.markdown("Identify hidden market regimes using automatically optimized Gaussian Hidden Markov Models.")
    st.caption("☁️ Cloud-powered: **EC2** (compute) · **S3** (chart storage) · **DynamoDB** (analysis logs)")

    st.sidebar.header("Asset Selection")
    selected_stock = st.sidebar.selectbox("Choose an Asset", list(POPULAR_TICKERS.keys()))

    if POPULAR_TICKERS[selected_stock] == "CUSTOM":
        ticker = st.sidebar.text_input("Enter Custom Ticker", value="TATAMOTORS.NS")
    else:
        ticker = POPULAR_TICKERS[selected_stock]
        st.sidebar.info(f"Ticker: `{ticker}`")

    st.sidebar.header("Timeframe")
    col1, col2 = st.sidebar.columns(2)
    start_date = col1.date_input("Start Date", datetime(2018, 1, 1))
    end_date   = col2.date_input("End Date", datetime.today())

    if start_date >= end_date:
        st.error("Invalid timeframe parameters specified.")
        return

    with st.spinner("Retrieving market data..."):
        df = fetch_data(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))

    if df.empty:
        st.error("Data retrieval failed. Verify the ticker symbol.")
        return

    with st.spinner("Initializing parameter optimization and model training..."):
        optimal_k, model, states = auto_optimize_hmm(df, max_states=5)
        st.sidebar.success(f"Algorithm converged at K={optimal_k} optimal states.")

    state_map                 = label_states(model)
    STATE_COLORS, STATE_NAMES = get_state_config(optimal_k)
    mapped_states             = np.vectorize(state_map.get)(states)

    current_label      = int(mapped_states[-1])
    current_state_name = STATE_NAMES[current_label]
    current_price      = df["Close"].iloc[-1]

    streak = 1
    for i in range(len(mapped_states) - 2, -1, -1):
        if mapped_states[i] == current_label:
            streak += 1
        else:
            break

    # ── Log to DynamoDB ───────────────────────────────────────────────────────
    logged = log_analysis_to_dynamodb(
        ticker, current_state_name, current_price,
        streak, optimal_k,
        start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
    )
    if logged:
        st.sidebar.success("✅ Analysis logged to DynamoDB")

    st.subheader(f"Current Regime Intelligence: {ticker}")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Current Regime", current_state_name)
    metric_cols[1].metric("Streak", f"{streak} days")
    metric_cols[2].metric("Latest Price", f"{current_price:,.2f}")
    metric_cols[3].metric("Data Points", f"{len(df)} days")

    st.markdown("---")

    with st.expander("📖 Methodology: How the Algorithm Classifies Regimes"):
        st.markdown("""
        * **Bull (Momentum):** Characterized by high positive mean returns and moderate-to-high volatility.
        * **Bear (Panic):** Characterized by extreme negative mean returns paired with massive volatility spikes.
        * **Sideways (Consolidation):** Characterized by mean returns hovering near 0.00% with compressed volatility.
        """)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Price & Regimes", "Regime Statistics", "State Transitions", "Model Validation", "☁️ Cloud Logs"
    ])

    with tab1:
        fig_price = plot_price_states(df, states, state_map, ticker, STATE_COLORS, STATE_NAMES, optimal_k)
        st.pyplot(fig_price)

        fig_prob = plot_state_probabilities(model, df, state_map, ticker, optimal_k, STATE_COLORS, STATE_NAMES)
        st.pyplot(fig_prob)

        if st.button("📤 Save Charts to S3"):
            with st.spinner("Uploading to S3..."):
                url1 = upload_figure_to_s3(fig_price, ticker, "price_states")
                url2 = upload_figure_to_s3(fig_prob, ticker, "state_probs")
            if url1:
                st.success(f"Price chart uploaded → [S3 Link]({url1})")
            if url2:
                st.success(f"Probability chart uploaded → [S3 Link]({url2})")

    with tab2:
        st.markdown("### Regime Statistics (Annualized)")
        stats_data = []
        inv_map    = {v: k for k, v in state_map.items()}
        for label_idx in range(optimal_k):
            raw_id    = inv_map.get(label_idx, label_idx)
            mean_r    = model.means_[raw_id, 0]
            mean_v    = model.means_[raw_id, 1]
            ann_return = mean_r * 252 * 100
            ann_vol    = mean_v * np.sqrt(252) * 100
            sharpe     = (mean_r * 252) / (mean_v * np.sqrt(252)) if mean_v > 0 else 0
            stats_data.append({
                "Regime Profile":            STATE_NAMES[label_idx],
                "Annualized Return (%)":     f"{ann_return:+.2f}%",
                "Annualized Volatility (%)": f"{ann_vol:.2f}%",
                "Sharpe Ratio":              f"{sharpe:.2f}"
            })
        st.table(pd.DataFrame(stats_data))

    with tab3:
        colA, colB = st.columns([1, 1])
        with colA:
            st.pyplot(plot_transition_matrix(model, state_map, optimal_k, STATE_NAMES))
        with colB:
            st.info("""
            **Transition Probability Matrix:**
            This matrix displays the probability of transitioning from the current state (Y-axis) to the next state (X-axis).
            Higher diagonal values = stronger regime persistence.
            """)

    with tab4:
        st.markdown("### Model Selection Criteria")
        st.write(f"Optimization selected K={optimal_k} based on lowest BIC.")
        if st.button("Generate AIC/BIC Evaluation Curve"):
            with st.spinner("Computing criteria models..."):
                st.pyplot(plot_aic_bic(df))

    with tab5:
        st.markdown("### ☁️ Recent Analysis Logs (DynamoDB)")
        st.caption("Every time you run an analysis, a record is automatically saved to AWS DynamoDB.")
        if st.button("🔄 Fetch Latest Logs"):
            with st.spinner("Querying DynamoDB..."):
                logs_df = fetch_recent_logs()
            if not logs_df.empty:
                display_cols = ["timestamp", "ticker", "regime", "latest_price", "streak_days", "optimal_k", "date_range"]
                display_cols = [c for c in display_cols if c in logs_df.columns]
                st.dataframe(logs_df[display_cols], use_container_width=True)
            else:
                st.info("No logs found yet.")

if __name__ == "__main__":
    main()