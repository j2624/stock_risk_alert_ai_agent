"""Experimental stock risk engine extracted from Kaggle notebook.

Global version: accepts Yahoo Finance tickers from major world exchanges
(e.g. AAPL, RELIANCE.NS, HSBA.L, 7203.T). Signal thresholds were calibrated
on 20 US stocks, so non-US reports carry an explicit warning.
"""

import os
import logging
import secrets
import pandas_market_calendars as mcal
import unicodedata
from threading import Lock
from fastapi import Query, Security
from fastapi.security import APIKeyHeader

import numpy as np
import pandas as pd
import json
import re
import requests
import yfinance as yf
from arch import arch_model
from scipy.stats import norm, t
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import xml.etree.ElementTree as ET
from fastapi import FastAPI, HTTPException
from pathlib import Path

# --- Global market support -------------------------------------------------
# Yahoo Finance suffix -> (exchange calendar, currency, news region, market name)
MARKETS = {
    "":    ("XNYS", "USD", "US", "United States"),
    ".NS": ("XBOM", "INR", "IN", "India (NSE)"),
    ".BO": ("XBOM", "INR", "IN", "India (BSE)"),
    ".L":  ("XLON", "GBP", "GB", "United Kingdom"),
    ".DE": ("XETR", "EUR", "DE", "Germany"),
    ".PA": ("XPAR", "EUR", "FR", "France"),
    ".AS": ("XAMS", "EUR", "NL", "Netherlands"),
    ".T":  ("XTKS", "JPY", "JP", "Japan"),
    ".HK": ("XHKG", "HKD", "HK", "Hong Kong"),
    ".TO": ("XTSE", "CAD", "CA", "Canada"),
    ".AX": ("XASX", "AUD", "AU", "Australia"),
    ".SA": ("BVMF", "BRL", "BR", "Brazil"),
}
CALIBRATED_MARKETS = {""}  # thresholds were calibrated on US stocks only
TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9\-]{0,11}(\.[A-Z]{1,2})?$")
_calendars = {}


def market_for(ticker):
    """Return (suffix, base_symbol, market_info) for a Yahoo Finance ticker."""
    ticker = ticker.strip().upper()
    if "." in ticker:
        base, _, ext = ticker.rpartition(".")
        suffix = "." + ext
    else:
        base, suffix = ticker, ""
    if suffix not in MARKETS:
        raise ValueError(
            f"Exchange suffix {suffix} not supported yet. Supported: "
            + ", ".join(s or "(US, no suffix)" for s in MARKETS)
        )
    return suffix, base, MARKETS[suffix]


def get_calendar(name):
    if name not in _calendars:
        _calendars[name] = mcal.get_calendar(name)
    return _calendars[name]


def completed_sessions(ticker, now=None):
    """Return (calendar, list of completed session dates) for the stock's exchange.

    A session counts as completed 60 minutes after its close, to allow for
    daily data publication.
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    calendar = get_calendar(market_for(ticker)[2][0])
    schedule = calendar.schedule(
        start_date=(now - pd.Timedelta(days=30)).date(),
        end_date=now.date()
    )
    done = schedule[schedule["market_close"] + pd.Timedelta(minutes=60) <= now]
    if done.empty:
        raise ValueError("No completed trading sessions")
    return calendar, [d.date() for d in done.index]

model_lock = Lock()


finbert_model_name = "ProsusAI/finbert"
finbert_tokenizer = AutoTokenizer.from_pretrained(
    finbert_model_name
)
finbert_model = (
    AutoModelForSequenceClassification
    .from_pretrained(finbert_model_name)
)
finbert_model.eval()
semantic_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

test_stocks = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "TSLA": "Tesla",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "META": "Meta",
    "JPM": "JPMorgan Chase",
    "BAC": "Bank of America",
    "GS": "Goldman Sachs",
    "JNJ": "Johnson & Johnson",
    "PFE": "Pfizer",
    "UNH": "UnitedHealth",
    "XOM": "ExxonMobil",
    "CVX": "Chevron",
    "WMT": "Walmart",
    "COST": "Costco",
    "KO": "Coca-Cola",
    "PG": "Procter & Gamble",
    "BA": "Boeing"
}

def retrieve_stock_data(ticker, period="5y"):

    # Standardise ticker symbol
    ticker = ticker.strip().upper()

    if not ticker:
        raise ValueError("Stock ticker is required")

    # Download historical stock data (raw and adjusted closes)
    raw = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    # Check data availability
    if raw.empty:
        raise ValueError(
            f"No stock data available for {ticker}"
        )

    # Handle MultiIndex columns
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = (
            raw.columns.get_level_values(0)
        )

    # Adjusted close; Yahoo sometimes leaves the newest adjusted close empty
    # for non-US exchanges, so fill it from the raw close and the latest
    # known adjustment ratio instead of losing the most recent session.
    close = raw["Close"].astype(float)
    if "Adj Close" in raw.columns:
        adjusted = raw["Adj Close"].astype(float)
        ratio = (adjusted / close).ffill()
        adjusted = adjusted.fillna(close * ratio)
    else:
        adjusted = close

    stock_data = pd.DataFrame({"Close": adjusted}, index=raw.index)

    # Sort dates and remove duplicates
    stock_data = stock_data.sort_index()

    stock_data = stock_data[
        ~stock_data.index.duplicated(keep="last")
    ]

    # Remove invalid closing prices
    stock_data = stock_data.replace(
        [np.inf, -np.inf], np.nan
    )

    stock_data = stock_data.dropna()

    stock_data = stock_data[
        stock_data["Close"] > 0
    ]

    # Calculate daily log returns in percentage
    stock_data["log_ret"] = (
        np.log(stock_data["Close"]).diff() * 100
    )

    stock_data = stock_data.dropna()

    # Minimum historical data requirement
    if len(stock_data) < 250:
        raise ValueError(
            "Insufficient historical stock data"
        )

    return stock_data

MODEL_NAMES = {"SkewStudent": "GJR-GARCH Skewed Student-t", "StudentsT": "GARCH Student-t"}

def fit_garch_model(returns, distribution="skewt", o=1):

    # Prepare return observations
    returns = pd.Series(returns).astype(float)

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Invalid return observations")

    if len(returns) < 250:
        raise ValueError(
            "Insufficient observations for GARCH"
        )

    if returns.std() <= 0:
        raise ValueError("Returns have zero variance")

    # Validate supported distribution
    if distribution not in ["normal", "t", "skewt"]:
        raise ValueError("Unsupported distribution")

    # Create GARCH model
    model = arch_model(
        returns,
        mean="Constant",
        vol="GARCH",
        p=1,
        o=o,
        q=1,
        dist=distribution
    )

    # Fit model
    fitted_model = model.fit(disp="off")

    # Verify convergence
    if fitted_model.convergence_flag != 0:
        raise RuntimeError(
            "GARCH model failed to converge"
        )

    return fitted_model

def forecast_volatility(fitted_model):

    # Verify model convergence
    if fitted_model.convergence_flag != 0:
        raise RuntimeError("Model failed to converge")

    # Generate one-day-ahead forecast
    forecast = fitted_model.forecast(
        horizon=1,
        reindex=False
    )

    # Extract predicted variance
    variance = float(
        forecast.variance.iloc[-1, 0]
    )

    # Validate predicted variance
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Invalid variance forecast")

    # Calculate predicted daily volatility
    volatility = np.sqrt(variance)

    # Calculate volatility persistence
    persistence = float(
        fitted_model.params["alpha[1]"]
        + fitted_model.params["beta[1]"]
        + 0.5 * fitted_model.params.get("gamma[1]", 0.0)
    )

    # Prepare structured output
    return {
        "predicted_variance": float(variance),
        "daily_volatility_percent": float(volatility),
        "volatility_persistence": persistence,
        "forecast_horizon": "Next Trading Day"
    }

def calculate_tail_risk(fitted_model):

    # Generate volatility forecast
    forecast = forecast_volatility(fitted_model)

    sigma = forecast["daily_volatility_percent"]

    mu = float(fitted_model.params["mu"])

    # Standardised (unit-variance) error distribution of the fitted model:
    # skewed Student-t for the main model, Student-t for the fallback.
    dist = fitted_model.model.distribution
    k = dist.num_params
    if k == 0:
        raise ValueError("Fat-tailed GARCH model required")
    dparams = fitted_model.params.iloc[-k:].to_numpy(dtype=float)

    if not np.isfinite([mu, sigma, *dparams]).all():
        raise ValueError("Invalid model parameters")

    if dparams[0] <= 2:
        raise ValueError("Invalid degrees of freedom")

    grid = (np.arange(1, 401) - 0.5) / 400

    risk_metrics = {}

    # Calculate 95% and 99% risk estimates
    for confidence in [0.95, 0.99]:

        alpha = 1 - confidence

        q = float(dist.ppf(alpha, dparams))

        # Value at Risk
        var = -(mu + sigma * q)

        # Expected Shortfall: average of the quantiles beyond VaR
        tail = np.asarray(dist.ppf(alpha * grid, dparams), dtype=float)
        es = -(mu + sigma * tail.mean())

        if not np.isfinite([var, es]).all():
            raise ValueError("Invalid risk estimates")

        level = int(round(confidence * 100))

        risk_metrics[f"VaR_{level}_percent"] = float(var)

        risk_metrics[f"ES_{level}_percent"] = float(es)

    return risk_metrics

def monitor_model_disagreement(returns, student_t_fit):

    # Fit GARCH Normal benchmark
    # Benchmark uses the same volatility equation with Normal errors,
    # so the comparison isolates the choice of error distribution.
    normal_fit = fit_garch_model(
        returns,
        distribution="normal",
        o=student_t_fit.model.volatility.o
    )

    # Generate both volatility forecasts
    normal_forecast = forecast_volatility(normal_fit)

    student_t_forecast = forecast_volatility(
        student_t_fit
    )

    normal_vol = normal_forecast[
        "daily_volatility_percent"
    ]

    student_t_vol = student_t_forecast[
        "daily_volatility_percent"
    ]

    # Calculate absolute disagreement
    absolute_disagreement = abs(
        normal_vol - student_t_vol
    )

    # Calculate relative disagreement
    average_volatility = (
        normal_vol + student_t_vol
    ) / 2

    relative_disagreement = (
        absolute_disagreement / average_volatility
    ) * 100

    # Classify model disagreement
    if relative_disagreement < 5:
        status = "Low Model Disagreement"

    elif relative_disagreement < 15:
        status = "Moderate Model Disagreement"

    else:
        status = "High Model Disagreement"

    # Return structured monitoring results
    return {
        "benchmark_model": "GJR-GARCH Normal" if student_t_fit.model.volatility.o else "GARCH Normal",
        "primary_model": MODEL_NAMES.get(type(student_t_fit.model.distribution).__name__, "GARCH Student-t"),

        "garch_normal_volatility_percent": float(
            normal_vol
        ),

        "garch_student_t_volatility_percent": float(
            student_t_vol
        ),

        "absolute_disagreement_percentage_points": float(
            absolute_disagreement
        ),

        "relative_disagreement_percent": float(
            relative_disagreement
        ),

        "disagreement_status": status,

        "thresholds_validated": False
    }

def analyse_sentiment(headline):

    # Validate input
    if not isinstance(headline, str):
        raise ValueError("Headline must be a string")

    if not headline.strip():
        raise ValueError("Headline cannot be empty")

    # Tokenise headline
    inputs = finbert_tokenizer(
        headline,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    # Generate predictions
    with torch.no_grad():
        outputs = finbert_model(**inputs)

    # Calculate sentiment probabilities
    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )[0]

    # Map probabilities to sentiment labels
    result = {
        finbert_model.config.id2label[i]:
        float(probability.item())

        for i, probability in enumerate(probabilities)
    }

    # Identify dominant sentiment
    result["sentiment"] = max(
        result,
        key=result.get
    )

    return result

def retrieve_financial_news(ticker, company_name):

    ticker = ticker.strip().upper()
    company_name = company_name.strip()

    if not ticker or not company_name:
        raise ValueError("Ticker and company name required")

    # Headlines use the plain symbol (RELIANCE, not RELIANCE.NS)
    _, base_symbol, market = market_for(ticker)
    region = market[2]

    # Google News RSS endpoint
    url = "https://news.google.com/rss/search"

    # Dynamic search query
    params = {
        "q": f'"{company_name}" stock when:7d',
        "hl": f"en-{region}",
        "gl": region,
        "ceid": f"{region}:en"
    }

    # Retrieve financial news
    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    # Parse RSS response
    root = ET.fromstring(response.content)

    articles = root.findall(".//item")

    news_records = []

    for article in articles:

        news_records.append({
            "Ticker": ticker,
            "Company": company_name,
            "Headline": article.findtext("title"),
            "Publisher": article.findtext("source"),
            "Published_Date": article.findtext("pubDate"),
            "URL": article.findtext("link")
        })

    # Convert into DataFrame
    news_df = pd.DataFrame(
        news_records,
        columns=[
            "Ticker",
            "Company",
            "Headline",
            "Publisher",
            "Published_Date",
            "URL"
        ]
    )

    # Convert publication timestamps
    news_df["Published_Date"] = pd.to_datetime(
        news_df["Published_Date"],
        utc=True,
        errors="coerce"
    )

    return news_df

def clean_financial_news(news_df, ticker, company_name):

    clean_df = news_df.copy()

    # Remove missing essential information
    clean_df = clean_df.dropna(
        subset=["Headline", "Published_Date", "URL"]
    )

    # Remove publisher suffix from headlines
    clean_df["Headline"] = clean_df.apply(
        lambda row: row["Headline"].removesuffix(
            " - " + str(row["Publisher"])
        ).strip(),
        axis=1
    )

    # Remove empty headlines
    clean_df = clean_df[
        clean_df["Headline"].str.strip() != ""
    ]

    # Remove outdated and future-dated news
    now = pd.Timestamp.now(tz="UTC")

    cutoff = now - pd.Timedelta(days=7)

    clean_df = clean_df[
        (clean_df["Published_Date"] >= cutoff)
        &
        (clean_df["Published_Date"] <= now)
    ]

    # Remove generic stock quote pages
    clean_df = clean_df[
        ~clean_df["Headline"].str.contains(
            r"Stock Price, News, Quote|Quote & History|Historical Data",
            case=False,
            na=False
        )
    ]

    # Preliminary company relevance filtering
    base_symbol = market_for(ticker)[1]
    pattern = (
        rf"\b{re.escape(company_name)}\b"
        rf"|\b{re.escape(base_symbol)}\b"
    )

    clean_df = clean_df[
        clean_df["Headline"].str.contains(
            pattern,
            case=False,
            na=False,
            regex=True
        )
    ]

    # Retain earliest publication for exact duplicates
    clean_df = clean_df.sort_values(
        "Published_Date"
    )

    clean_df = clean_df.drop_duplicates(
        subset=["Headline"]
    )

    return clean_df.reset_index(drop=True)

def analyse_news_sentiment(clean_news_df):

    sentiment_df = clean_news_df.copy()

    # Analyse all headlines
    results = [
        analyse_sentiment(headline)
        for headline in sentiment_df["Headline"]
    ]

    scores_df = pd.DataFrame(
        results,
        index=sentiment_df.index,
        columns=[
            "positive",
            "negative",
            "neutral",
            "sentiment"
        ]
    )

    sentiment_df = pd.concat(
        [sentiment_df, scores_df],
        axis=1
    )

    # Calculate confidence and uncertainty
    probabilities = sentiment_df[
        ["positive", "negative", "neutral"]
    ].to_numpy(dtype=float)

    sorted_scores = np.sort(
        probabilities,
        axis=1
    )

    sentiment_df["Confidence"] = (
        sorted_scores[:, -1]
    )

    sentiment_df["Confidence_Margin"] = (
        sorted_scores[:, -1]
        - sorted_scores[:, -2]
    )

    # Identify uncertain predictions
    sentiment_df["Reliability_Status"] = np.where(
        (sentiment_df["Confidence"] < 0.60)
        |
        (sentiment_df["Confidence_Margin"] < 0.15),

        "Uncertain",
        "Higher Confidence"
    )

    return sentiment_df

def detect_semantic_duplicates(sentiment_df, threshold=0.75):

    duplicate_pairs = []

    headlines = sentiment_df["Headline"].tolist()

    # Handle insufficient news data
    if len(headlines) < 2:
        return pd.DataFrame(
            columns=[
                "Headline_A",
                "Headline_B",
                "Semantic_Similarity"
            ]
        )

    # Generate semantic embeddings
    embeddings = semantic_model.encode(
        headlines,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # Calculate cosine similarity
    similarity_matrix = cosine_similarity(
        embeddings
    )

    # Identify potentially duplicated events
    for i in range(len(headlines)):

        for j in range(i + 1, len(headlines)):

            similarity = similarity_matrix[i, j]

            if similarity >= threshold:

                duplicate_pairs.append({
                    "Headline_A": headlines[i],
                    "Headline_B": headlines[j],
                    "Semantic_Similarity": float(
                        similarity
                    )
                })

    duplicate_df = pd.DataFrame(
        duplicate_pairs,
        columns=[
            "Headline_A",
            "Headline_B",
            "Semantic_Similarity"
        ]
    )

    return duplicate_df.sort_values(
        "Semantic_Similarity",
        ascending=False
    ).reset_index(drop=True)

def prepare_news_events(sentiment_df, duplicate_df):

    event_df = sentiment_df.copy()

    # Create unique provisional event IDs
    event_df["Event_ID"] = [
        f"EVENT_{i+1:03d}"
        for i in range(len(event_df))
    ]

    # Identify potential duplicate headlines
    flagged_headlines = (
        set(duplicate_df["Headline_A"])
        |
        set(duplicate_df["Headline_B"])
    )

    # Flag potential duplicates
    event_df["Potential_Duplicate"] = (
        event_df["Headline"].isin(
            flagged_headlines
        )
    )

    # Assign review status
    event_df["Duplicate_Review_Status"] = np.where(
        event_df["Potential_Duplicate"],
        "Review Required",
        "No Duplicate Flag"
    )

    return event_df

def calculate_weighted_news_sentiment(
    event_df, half_life=2
):

    weighted_df = event_df.copy()

    if half_life <= 0:
        raise ValueError("Half-life must be positive")

    # Current assessment timestamp
    reference_time = pd.Timestamp.now(tz="UTC")

    # Calculate news age in days
    weighted_df["Age_Days"] = (
        reference_time
        - weighted_df["Published_Date"]
    ).dt.total_seconds() / 86400

    # Validate news age
    valid_age = (
        weighted_df["Age_Days"].notna()
        &
        (weighted_df["Age_Days"] >= 0)
        &
        (weighted_df["Age_Days"] <= 7)
    )

    # Calculate exponential decay
    decay_constant = np.log(2) / half_life

    weighted_df["Freshness_Weight"] = np.where(
        valid_age,
        np.exp(
            -decay_constant * weighted_df["Age_Days"]
        ),
        np.nan
    )

    # Calculate individual sentiment score
    weighted_df["Sentiment_Score"] = (
        weighted_df["positive"]
        - weighted_df["negative"]
    )

    # Select eligible headlines
    eligible_df = weighted_df[
        (
            weighted_df["Reliability_Status"]
            == "Higher Confidence"
        )
        &
        weighted_df["Freshness_Weight"].notna()
        &
        np.isfinite(weighted_df["Sentiment_Score"])
    ].copy()

    # Calculate weighted contribution
    eligible_df["Weighted_Sentiment"] = (
        eligible_df["Sentiment_Score"]
        * eligible_df["Freshness_Weight"]
    )

    total_weight = eligible_df[
        "Freshness_Weight"
    ].sum()

    # Calculate overall sentiment score
    if total_weight > 0:

        overall_sentiment = float(
            eligible_df["Weighted_Sentiment"].sum()
            / total_weight
        )

    else:

        overall_sentiment = None

    return (
        overall_sentiment,
        weighted_df,
        eligible_df
    )

def summarise_news_intelligence(
    ticker,
    company_name,
    event_df,
    duplicate_df
):

    # Calculate weighted news sentiment
    score, weighted_df, eligible_df = (
        calculate_weighted_news_sentiment(event_df)
    )

    # News quality metrics
    total_events = len(weighted_df)

    eligible_events = len(eligible_df)

    uncertain_events = int(
        (weighted_df["Reliability_Status"]
         == "Uncertain").sum()
    )

    invalid_timestamps = int(
        weighted_df["Freshness_Weight"].isna().sum()
    )

    coverage = (
        eligible_events / total_events
        if total_events > 0 else 0
    )

    # Assess news data quality
    if eligible_events < 5:
        quality_status = "Insufficient News Data"

    elif coverage < 0.70:
        quality_status = "Limited News Coverage"

    else:
        quality_status = "Adequate News Coverage"

    # Classify overall sentiment
    if score is None:
        sentiment_status = "Insufficient Data"

    elif score <= -0.10:
        sentiment_status = "Negative News Sentiment"

    elif score >= 0.10:
        sentiment_status = "Positive News Sentiment"

    else:
        sentiment_status = "Neutral or Mixed News Sentiment"

    # Prepare structured JSON-compatible output
    return {
        "ticker": ticker,

        "company": company_name,

        "assessment_time": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "total_event_groups": int(total_events),

        "eligible_events": int(eligible_events),

        "uncertain_events": uncertain_events,

        "invalid_timestamps": invalid_timestamps,

        "news_coverage_percent": round(
            float(coverage * 100), 2
        ),

        "sentiment_score": (
            round(float(score), 4)
            if score is not None else None
        ),

        "sentiment_status": sentiment_status,

        "news_quality_status": quality_status,

        "potential_duplicate_pairs": int(
            len(duplicate_df)
        ),

        "duplicate_events_verified": False,

        "validation_status": "Experimental Prototype"
    }

def detect_extreme_market_shocks(
    returns,
    threshold=10,
    lookback=30
):

    recent_returns = returns.dropna().tail(lookback)

    extreme_shocks = recent_returns[
        recent_returns.abs() >= threshold
    ]

    shock_report = {
        "lookback_trading_days": lookback,

        "observations_available": len(recent_returns),

        "shock_threshold_percent": threshold,

        "extreme_shock_count": len(extreme_shocks),

        "largest_absolute_return_percent": (
            float(recent_returns.abs().max())
            if not recent_returns.empty
            else None
        ),

        "extreme_shocks": [
            {
                "date": date.strftime("%Y-%m-%d"),
                "log_return_percent": round(float(value), 4)
            }
            for date, value in extreme_shocks.items()
        ]
    }

    return shock_report

def normalise_headline(headline):

    headline = unicodedata.normalize(
        "NFKC", str(headline)
    )

    headline = headline.casefold()

    headline = re.sub(
        r"\s+", " ", headline
    ).strip()

    return headline

def remove_confirmed_news_duplicates(news_df):

    clean_df = news_df.copy()

    clean_df["Normalised_Headline"] = (
        clean_df["Headline"].apply(
            normalise_headline
        )
    )

    clean_df = clean_df.sort_values(
        "Published_Date"
    )

    clean_df = clean_df.drop_duplicates(
        subset=["Normalised_Headline"],
        keep="first"
    )

    return clean_df.reset_index(drop=True)

def run_news_intelligence(ticker, company_name):

    # Retrieve financial news
    news_df = retrieve_financial_news(
        ticker, company_name
    )

    # Clean financial news
    clean_df = clean_financial_news(
        news_df, ticker, company_name
    )

    # Remove normalised exact duplicates
    clean_df = remove_confirmed_news_duplicates(
        clean_df
    )

    # Analyse financial sentiment
    sentiment_df = analyse_news_sentiment(
        clean_df
    )

    # Identify potential semantic duplicates
    duplicate_df = detect_semantic_duplicates(
        sentiment_df,
        threshold=0.75
    )

    # Prepare news events
    event_df = prepare_news_events(
        sentiment_df,
        duplicate_df
    )

    # Generate news intelligence report
    news_output = summarise_news_intelligence(
        ticker,
        company_name,
        event_df,
        duplicate_df
    )

    return news_output

def describe_price_trend(close, window=200, band=1.0):
    # Plain fact: where the latest close sits against its 200-day average.
    # Not a forecast and not a buy or sell signal.
    close = close.dropna()
    if len(close) < window:
        return {"trend_status": "Not enough data", "trend_window_days": window,
                "latest_close": None, "moving_average": None, "percent_from_average": None}
    latest = float(close.iloc[-1])
    avg = float(close.iloc[-window:].mean())
    gap = (latest / avg - 1) * 100
    if gap > band:
        status = "Above 200-day average"
    elif gap < -band:
        status = "Below 200-day average"
    else:
        status = "Near 200-day average"
    return {"trend_status": status, "trend_window_days": window,
            "latest_close": round(latest, 4), "moving_average": round(avg, 4),
            "percent_from_average": round(gap, 2),
            "trend_note": "Describes recent price position only; not a forecast or a buy/sell signal."}

def run_quantitative_risk(ticker, company_name):

    ticker = ticker.strip().upper()

    # Retrieve stock data
    stock_df = retrieve_stock_data(ticker)

    # Exclude a bar for a session that has not finished yet (market still open),
    # so the model only uses completed daily closes.
    _, sessions = completed_sessions(ticker)
    bar_dates = [pd.Timestamp(i).date() for i in stock_df.index]
    keep = [d <= sessions[-1] for d in bar_dates]
    incomplete_bar_excluded = not all(keep)
    stock_df = stock_df[keep]

    if len(stock_df) < 250:
        raise ValueError("Insufficient historical stock data")

    returns = stock_df["log_ret"]

    # Fit GARCH model
    # Main model: GJR-GARCH(1,1) with skewed Student-t errors (best in the
    # 3-year backtest). Falls back to GARCH(1,1) Student-t if it fails to fit.
    try:
        fitted_model = fit_garch_model(returns, distribution="skewt", o=1)
        model_name = "GJR-GARCH(1,1) Skewed Student-t"
        calculate_tail_risk(fitted_model)
    except (RuntimeError, ValueError):
        fitted_model = fit_garch_model(returns, distribution="t", o=0)
        model_name = "GARCH(1,1) Student-t (fallback)"

    # Generate volatility forecast
    volatility_output = forecast_volatility(
        fitted_model
    )

    # Calculate tail risk
    tail_risk_output = calculate_tail_risk(
        fitted_model
    )

    # Monitor model disagreement
    monitoring_output = monitor_model_disagreement(
        returns,
        fitted_model
    )

    # Detect recent market shocks
    shock_output = detect_extreme_market_shocks(
        returns,
        threshold=10,
        lookback=30
    )

    _, _, market = market_for(ticker)

    quantitative_output = {
        "ticker": ticker,
        "company": company_name,
        "market": market[3],
        "currency": market[1],
        "model": model_name,
        "latest_stock_data": (
            stock_df.index.max().isoformat()
        ),
        "historical_observations": int(len(stock_df)),
        "model_converged": bool(
            fitted_model.convergence_flag == 0
        ),
        **volatility_output,
        **tail_risk_output,
        "market_shock_detection": shock_output,
        "price_trend": describe_price_trend(stock_df["Close"]),
        "incomplete_session_excluded": incomplete_bar_excluded,
        "shock_threshold_validated": False,
        "return_type": "Log Return",
        "validation_status": "Experimental Prototype"
    }

    return quantitative_output, monitoring_output

def base_validate_risk_report(report):

    risk = report["quantitative_risk"]
    monitoring = report["model_monitoring"]

    errors = []
    warnings = []

    # Check model convergence
    if not risk["model_converged"]:
        errors.append("Model failed to converge")

    # Validate numerical risk metrics
    required_metrics = [
        "daily_volatility_percent",
        "predicted_variance",
        "VaR_95_percent",
        "VaR_99_percent",
        "ES_95_percent",
        "ES_99_percent"
    ]

    for metric in required_metrics:

        value = risk.get(metric)

        if value is None or not np.isfinite(value):
            errors.append(f"Invalid metric: {metric}")

    # Check risk consistency
    if not errors:

        if risk["daily_volatility_percent"] <= 0 or risk["predicted_variance"] <= 0:
            errors.append("Invalid volatility")

        if risk["VaR_99_percent"] < risk["VaR_95_percent"]:
            errors.append("Inconsistent VaR")

        for level in [95, 99]:

            if risk[f"ES_{level}_percent"] < risk[f"VaR_{level}_percent"]:
                errors.append(f"Inconsistent ES {level}")

    # Check model disagreement
    if monitoring["relative_disagreement_percent"] >= 15:
        warnings.append("High model disagreement")

    # Check recent market shocks
    shocks = risk.get("market_shock_detection", {})

    if shocks.get("extreme_shock_count", 0) > 0:
        warnings.append(
            "Extreme returns detected: verify market data"
        )

    # Check news uncertainty
    news = report["news_intelligence"]

    if news.get("news_available") is False:
        warnings.append("News temporarily unavailable; risk assessment uses market data only")

    if news["news_coverage_percent"] < 70:
        warnings.append("Limited eligible news coverage")

    if not news.get("duplicate_events_verified", False):
        warnings.append("News event duplicates unverified")

    return {
        "technical_status": (
            "BLOCKED" if errors
            else "REVIEW REQUIRED" if warnings
            else "CHECKS PASSED"
        ),
        "errors": errors,
        "warnings": warnings,
        "commercially_validated": False
    }

def generate_financial_signal(report):
    """Experimental next-trading-day VaR classification for paper testing."""
    import math
    safety = report.get("safety_assessment", {})
    risk = report.get("quantitative_risk", {})
    warnings = safety.get("warnings", [])
    result = {
        "risk_level": "GREY",
        "message": "Unable to assess reliably.",
        "technical_status": safety.get("technical_status", "UNAVAILABLE"),
        "warnings": warnings,
        "commercially_validated": False,
        "validation_status": "Experimental paper testing only",
        "forecast_horizon": "Next Trading Day",
        "risk_basis": "95% VaR in daily log-return percentage units"
    }
    value = risk.get("VaR_95_percent")
    if (safety.get("technical_status") not in ("CHECKS PASSED", "REVIEW REQUIRED")
            or safety.get("errors") != []
            or safety.get("data_freshness", {}).get("data_status") not in ("CURRENT DATA", "DELAYED ONE SESSION")
            or risk.get("model_converged") is not True
            or isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        return result
    try:
        config = json.loads(Path(__file__).with_name("financial_risk_config.json").read_text(encoding="utf-8-sig"))
        green = config["green_threshold"]
        red = config["red_threshold"]
        if (config.get("model") not in ("GARCH(1,1) Student-t", "GJR-GARCH(1,1) Skewed Student-t")
                or config.get("risk_metric") != "VaR_95"
                or config.get("forecast_horizon") != "Next Trading Day"
                or (green, red) != (2.418991048119106, 4.262167018491684)):
            raise ValueError("Unexpected experimental configuration")
    except (OSError, ValueError, TypeError, KeyError):
        result["warnings"] = list(warnings) + ["Financial risk configuration missing or invalid"]
        return result
    # The color represents model-estimated risk, not data verification or a buy/sell recommendation.
    if value <= green:
        result.update(risk_level="GREEN", message="Lower estimated risk; losses remain possible.")
    elif value >= red:
        result.update(risk_level="RED", message="High estimated risk. Significant loss potential.")
    else:
        result.update(risk_level="AMBER", message="Be cautious. Elevated estimated risk.")
    # Preserve the high-risk warning, but do not present green/amber as reliable
    # when the quantitative checks explicitly call for market-data/model review.
    if result["risk_level"] != "RED" and any(w in warnings for w in (
            "High model disagreement", "Extreme returns detected: verify market data")):
        result.update(risk_level="GREY", message="Unable to assess reliably; quantitative review required.")
    result["green_threshold"] = green
    result["red_threshold"] = red
    if market_for(report["ticker"])[0] not in CALIBRATED_MARKETS:
        result["thresholds_calibrated_for_market"] = False
        result["warnings"] = list(result["warnings"]) + [
            "Signal thresholds were calibrated on US stocks; "
            "treat colours for this market as indicative only"
        ]
    else:
        result["thresholds_calibrated_for_market"] = True
    return result


def run_stock_risk_agent(ticker, company_name):

    ticker = ticker.strip().upper()
    company_name = company_name.strip()

    if not ticker or not company_name:
        raise ValueError("Ticker and company name required")

    quantitative_output, monitoring_output = (
        run_quantitative_risk(
            ticker, company_name
        )
    )

    try:
        news_output = run_news_intelligence(ticker, company_name)
    except (requests.exceptions.RequestException, ET.ParseError):
        logging.exception("News retrieval unavailable; quantitative assessment only")
        news_output = {
            "ticker": ticker,
            "company": company_name,
            "assessment_time": pd.Timestamp.now(tz="UTC").isoformat(),
            "total_event_groups": 0,
            "eligible_events": 0,
            "uncertain_events": 0,
            "invalid_timestamps": 0,
            "news_coverage_percent": 0.0,
            "sentiment_score": None,
            "sentiment_status": "News temporarily unavailable",
            "news_quality_status": "Unavailable - quantitative assessment only",
            "potential_duplicate_pairs": 0,
            "duplicate_events_verified": False,
            "validation_status": "Experimental Prototype",
            "news_available": False
        }

    monitoring_output["interpretation"] = (
        "Model agreement does not guarantee "
        "forecasting accuracy or low financial risk."
    )

    report = {
        "agent_name": "Stock Risk Alert AI Agent",
        "ticker": ticker,
        "company": company_name,

        "report_generated_at": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "quantitative_risk": quantitative_output,
        "news_intelligence": news_output,
        "model_monitoring": monitoring_output,

        "validation_status": "Experimental Prototype",

        "disclaimer": (
            "Model-based financial risk information, "
            "not investment advice. "
            "Predictions are not guaranteed."
        )
    }

    # Automatic safety assessment
    report["safety_assessment"] = validate_risk_report(
        report
    )

    # Block reports containing invalid calculations
    if report["safety_assessment"]["technical_status"] == "BLOCKED":
        raise ValueError(
            report["safety_assessment"]["errors"]
        )

    report["financial_signal"] = generate_financial_signal(report)

    json.dumps(report, allow_nan=False)

    return report

def detect_risk_change(
    previous_report,
    current_report,
    threshold=20
):

    if previous_report["ticker"] != current_report["ticker"]:
        raise ValueError("Stock ticker mismatch")

    previous_risk = previous_report["quantitative_risk"]

    current_risk = current_report["quantitative_risk"]

    previous_vol = previous_risk["daily_volatility_percent"]

    current_vol = current_risk["daily_volatility_percent"]

    if not np.isfinite([previous_vol, current_vol]).all():
        raise ValueError("Invalid volatility")

    if previous_vol <= 0 or current_vol <= 0:
        raise ValueError("Volatility must be positive")

    change = (
        (current_vol - previous_vol)
        / previous_vol
    ) * 100

    if change >= threshold:

        status = "Risk Increased"

    elif change <= -threshold:

        status = "Risk Decreased"

    else:

        status = "No Significant Risk Change"

    return {
        "ticker": current_report["ticker"],
        "previous_volatility": float(previous_vol),
        "current_volatility": float(current_vol),
        "relative_change_percent": round(float(change), 2),
        "alert_threshold_percent": threshold,
        "alert_required": bool(abs(change) >= threshold),
        "risk_change_status": status,
        "threshold_validated": False
    }

def assess_daily_risk_change(report):
    """Compare the first saved assessment of each distinct market-data date.

    An alert is a candidate, not proof of email delivery. Single-process prototype.
    """
    ticker = report["ticker"]
    date = pd.Timestamp(report["quantitative_risk"]["latest_stock_data"]).date().isoformat()
    current = report.get("financial_signal", {})
    level = current.get("risk_level", "GREY")
    ranks = {"GREEN": 0, "AMBER": 1, "RED": 2}
    result = {"alert_required": False, "status": "NO_BASELINE",
              "message": "First assessment; no earlier saved baseline.",
              "current_date": date, "current_level": level,
              "previous_date": None, "previous_level": None,
              "alert_id": None, "commercially_validated": False}
    if (report_folder / f"{ticker}_{date}.json").exists():
        result.update(status="SAME_SESSION", message="This market-data date already has a saved assessment; no new daily change alert.")
        return result
    candidates = sorted((p for p in report_folder.glob(f"{ticker}_*.json")
                         if p.stem[len(ticker)+1:] < date), reverse=True)
    if not candidates:
        return result
    try:
        previous = json.loads(candidates[0].read_text(encoding="utf-8-sig"))
        previous_date = pd.Timestamp(previous["quantitative_risk"]["latest_stock_data"]).date().isoformat()
        old = previous["financial_signal"]
        old_level = old["risk_level"]
        if (previous["ticker"] != ticker or previous_date >= date
                or candidates[0].stem != f"{ticker}_{previous_date}"
                or old_level not in (*ranks, "GREY") or level not in (*ranks, "GREY")):
            raise ValueError("Invalid baseline")
        if level in ranks and old_level in ranks:
            for key in ("green_threshold", "red_threshold", "risk_basis", "forecast_horizon"):
                if key not in current or current[key] != old.get(key):
                    raise ValueError("Incompatible risk configuration")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        result.update(status="BASELINE_UNAVAILABLE", message="Previous saved assessment cannot be compared reliably.")
        return result
    result.update(previous_date=previous_date, previous_level=old_level)
    if level == old_level:
        result.update(status="UNCHANGED", message="No change in risk category since the previous saved assessment.")
    elif level == "GREY":
        result.update(status="ASSESSMENT_UNAVAILABLE", message="Reliable assessment unavailable; do not interpret as lower risk.")
    elif old_level == "GREY":
        result.update(status="ASSESSMENT_RESTORED", message=f"Assessment available again: {level}. No comparable previous financial risk level.")
    elif ranks[level] > ranks[old_level]:
        result.update(status="RISK_INCREASED", message=f"Estimated risk increased from {old_level} to {level}.")
    else:
        result.update(status="RISK_DECREASED", message=f"Estimated risk decreased from {old_level} to {level}; losses remain possible.")
    if result["status"] != "UNCHANGED":
        result.update(alert_required=True, alert_id=f"{ticker}:{date}:{old_level}:{level}")
    return result


def save_risk_report(report):

    ticker = report["ticker"]

    data_date = pd.Timestamp(
        report["quantitative_risk"]["latest_stock_data"]
    ).strftime("%Y-%m-%d")

    file_path = report_folder / (
        f"{ticker}_{data_date}.json"
    )

    # Preserve the first assessment of each market-data date.
    if not file_path.exists():
        temporary_path = file_path.with_suffix(".tmp")
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, allow_nan=False)
        os.replace(temporary_path, file_path)

    return str(file_path)

def validate_stock_identity(ticker, company_name):

    ticker = ticker.strip().upper()
    company_name = " ".join(company_name.split())

    if not TICKER_PATTERN.match(ticker):
        raise ValueError(
            "Invalid ticker format. Examples: AAPL, RELIANCE.NS, HSBA.L, 7203.T"
        )

    market_for(ticker)  # raises if the exchange is not supported

    # Original 20 test stocks keep their checked company names
    if ticker in test_stocks:
        expected_company = test_stocks[ticker]
        if company_name.casefold() != expected_company.casefold():
            raise ValueError(
                "Ticker and company name do not match"
            )
        return ticker, expected_company

    if not 2 <= len(company_name) <= 100:
        raise ValueError("Company name required")

    return ticker, company_name

def validate_data_freshness(latest_stock_data, ticker="AAPL"):

    now = pd.Timestamp.now(tz="UTC")

    calendar, sessions = completed_sessions(ticker, now)

    expected_date = sessions[-1]

    actual_date = pd.Timestamp(latest_stock_data).date()

    if actual_date > now.tz_convert(calendar.tz).date():
        status = "INVALID FUTURE DATA"

    elif actual_date > expected_date:
        status = "UNCOMPLETED OR INVALID SESSION"

    elif actual_date == expected_date:
        status = "CURRENT DATA"

    elif len(sessions) >= 2 and actual_date == sessions[-2]:
        # Yahoo sometimes publishes the latest daily close late (often for
        # non-US markets, occasionally for US stocks overnight). One missing
        # session is allowed and flagged in the report; more is blocked.
        status = "DELAYED ONE SESSION"

    else:
        status = "STALE DATA"

    return {
        "expected_latest_date": str(expected_date),
        "actual_latest_date": str(actual_date),
        "data_status": status
    }

def validate_risk_report(report):

    assessment = base_validate_risk_report(report)

    freshness = validate_data_freshness(
        report["quantitative_risk"]["latest_stock_data"],
        report["ticker"]
    )

    assessment["data_freshness"] = freshness

    status = freshness["data_status"]

    if status == "DELAYED ONE SESSION":
        assessment["warnings"].append(
            "Market data is one trading session behind (latest available "
            + freshness["actual_latest_date"] + ", expected "
            + freshness["expected_latest_date"] + ")"
        )
        if assessment["technical_status"] == "CHECKS PASSED":
            assessment["technical_status"] = "REVIEW REQUIRED"

    # Block stale or invalid market data
    elif status != "CURRENT DATA":

        assessment["errors"].append(
            status + ": expected " + freshness["expected_latest_date"]
            + ", latest available " + freshness["actual_latest_date"]
        )

        assessment["technical_status"] = "BLOCKED"

    return assessment

report_folder = Path(os.environ.get("REPORT_DIR", "risk_reports"))
API_KEY = os.environ.get("STOCK_RISK_API_KEY", "")
if len(API_KEY) < 32:
    raise RuntimeError("Set STOCK_RISK_API_KEY to a secret of at least 32 characters")

app = FastAPI(title="Stock Risk Alert AI Agent", version="1.0.0")
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def require_key(key: str = Security(key_header)):
    if not key or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized access")

@app.get("/")
def home():
    return {"agent": "Stock Risk Alert AI Agent", "validation_status": "Experimental Prototype",
            "supported_exchanges": {s or "US": m[3] for s, m in MARKETS.items()}}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/risk", dependencies=[Security(require_key)])
def get_stock_risk(ticker: str = Query(..., min_length=1, max_length=15), company_name: str = Query(..., min_length=1, max_length=100)):
    try:
        ticker, company_name = validate_stock_identity(ticker, company_name)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    try:
        with model_lock:
            report = run_stock_risk_agent(ticker, company_name)
            report_folder.mkdir(parents=True, exist_ok=True)
            report["risk_change"] = assess_daily_risk_change(report)
            save_risk_report(report)
        return report
    except ValueError as error:
        message = str(error)
        if "No stock data" in message or "Insufficient historical" in message:
            raise HTTPException(status_code=400, detail=message)
        logging.exception("Risk assessment blocked")
        raise HTTPException(status_code=503, detail="Risk assessment unavailable: " + message[:200])
    except Exception:
        logging.exception("Risk assessment failed")
        raise HTTPException(status_code=503, detail="Risk assessment unavailable")

