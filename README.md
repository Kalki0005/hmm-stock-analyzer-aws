# HMM Market Regime Analyzer — AWS Cloud Deployment

Cloud-deployed version of my [Hidden Markov Model market regime detector](https://github.com/Kalki0005/Global-Stock-Market-Analysis-using-HMM):
a Streamlit app that identifies bull/bear/sideways market regimes from live price data,
with generated charts persisted to **Amazon S3** and analysis results stored in
**DynamoDB** via boto3.

**Stack:** Python, Streamlit, hmmlearn, yfinance, boto3 (S3 + DynamoDB)

```bash
pip install streamlit yfinance hmmlearn numpy pandas matplotlib seaborn boto3
# configure AWS credentials (aws configure), set your S3 bucket/region in app.py
streamlit run app.py
```

See `HMM Cloud Project Report.pdf` for architecture and results.
*Academic project — Cloud Computing, B.Tech IT.*
