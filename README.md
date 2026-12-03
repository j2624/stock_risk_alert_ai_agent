# Stock Risk Alert AI Agent

*We assess the risk. You make the decision.*

An experimental AI agent that estimates a stock's **next-trading-day risk** and emails a plain-language report with a traffic-light signal. It supports stocks on **12 exchanges** (US, India NSE/BSE, UK, Germany, France, Netherlands, Japan, Hong Kong, Canada, Australia, Brazil) and has passed live tests on US, UK, Indian and Japanese stocks.

> 🧪 Free beta for learning and paper testing. **Not investment advice. Invest at your own risk.**

## What the report contains

| Part | What it shows |
|---|---|
| 🚦 Signal | Green / Amber / Red from the next-day 95% Value at Risk, or **Grey** when a safety check fails |
| 💰 In simple words | "If you invest ₹10,000, on a bad day you could lose about ₹…", in the stock's own currency |
| 📈 Quant detail | Daily volatility, VaR 95/99, Expected Shortfall 95/99, volatility persistence |
| 📰 News | 7-day headline sentiment scored by FinBERT, with coverage and quality |
| ✅ Self-check | Data freshness, model convergence, model disagreement, extreme-move warnings |

## How it works

```
n8n form (symbol + market + email)
   └─► HTTP request (API key) ─► Modal web endpoint (FastAPI, main.py)
                                   ├─ Yahoo Finance daily closes (5 years)
                                   ├─ GJR-GARCH(1,1) skewed Student-t → volatility, VaR, ES
                                   ├─ GJR-GARCH Normal benchmark → model disagreement
                                   ├─ Google News RSS → FinBERT sentiment, MiniLM de-duplication
                                   └─ Safety checks → signal
   └─► n8n gate (If) ─► Gmail report to the requester
```

### Signal rules

| Signal | Rule (VaR 95%, daily log-return %) |
|---|---|
| 🟢 Green | ≤ 2.42% |
| 🟡 Amber | between 2.42% and 4.26% |
| 🔴 Red | ≥ 4.26% |
| ⚪ Grey | stale data, failed checks, a daily move of 10% or more in the last 30 sessions, or high model disagreement |

Thresholds were calibrated on 20 US stocks, so for other markets the report flags the colour as indicative.

### Safety checks

- Each exchange uses its own trading calendar (`pandas-market-calendars`). A session only counts 60 minutes after its close.
- A bar for a session that is still open is excluded before modelling.
- Outside the US, data that is exactly one session late (common on Yahoo) is accepted with a visible warning. Anything older is blocked.
- If Yahoo leaves the newest adjusted close empty, it is rebuilt from the raw close and the latest adjustment ratio.
- VaR/ES consistency, model convergence and Normal vs skewed-t disagreement are checked on every run.

## Repository layout

| Path | Purpose |
|---|---|
| `main.py` | Risk engine and FastAPI app (`/`, `/health`, `/risk`) |
| `modal_app.py` | Modal deployment (image, volume for saved reports, secret) |
| `financial_risk_config.json` | Signal thresholds |
| `requirements.txt` | Python dependencies |
| `n8n_http_request_url.txt` | n8n expression that adds the market suffix (`RELIANCE` + India (NSE) → `RELIANCE.NS`) |
| `email/` | Email templates: plain-language summary box and full technical report |
| `website/index.html` | Landing page with 3D globe, sample reports, 3D risk chart and symbol finder |

## Run it

```bash
pip install -r requirements.txt
export STOCK_RISK_API_KEY="<at least 32 random characters>"
uvicorn main:app --host 127.0.0.1 --port 8000
# GET /risk?ticker=RELIANCE.NS&company_name=Reliance%20Industries  (header X-API-Key)
```

Deploy to Modal (create a secret named `stock-risk-secret` holding `STOCK_RISK_API_KEY` first):

```bash
modal deploy modal_app.py
```

## Limitations

- Experimental prototype. Thresholds and signals are not independently or commercially validated.
- Yahoo Finance and Google News data can be delayed, incomplete or rate-limited.
- A risk estimate is not a forecast of price direction. Green does not mean safe.

## Author

**Jyothi Prabhu (Sparky)** · [Kaggle](https://www.kaggle.com/jyothiprabhu) · [GitHub](https://github.com/j2624)

## Backtest

`backtest/var_backtest.py` replays the model day by day on 20 stocks in 6 markets over the last 3 years
(15,000 stock-days) and checks every one-day VaR forecast against the next day's real loss
(Kupiec, Christoffersen and Basel traffic-light tests). Run on Kaggle or Colab with internet:
`python var_backtest.py` (live model) or `python var_backtest.py --compare` (model comparison).

| Model | Beyond VaR 95% (target 5%) | Beyond VaR 99% (target 1%) | Pass 95% | Pass 99% | Basel green |
|---|---|---|---|---|---|
| GARCH-t (previous) | 5.69% | 1.33% | 14/20 | 16/20 | 13/20 |
| GJR-GARCH-t | 5.53% | 1.27% | 16/20 | 16/20 | 16/20 |
| **GJR-GARCH skewed-t (current)** | **5.42%** | **1.17%** | **19/20** | **18/20** | **16/20** |
| GARCH-t +10% buffer | 4.63% | 1.01% | 18/20 | 20/20 | 15/20 |

No stock fell in the Basel red zone under any model. Losses over 3% were about 6-7x more common
on RED-signal days than on GREEN-signal days. Results are historical and do not guarantee future accuracy.
