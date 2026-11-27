# Stock Predictor 2.0

A Python stock-screening prototype that combines financial fundamentals and historical market data to estimate whether a stock may outperform the S&P 500. It can collect data from Financial Modeling Prep (FMP) and Yahoo Finance, train a stacked machine-learning classifier, and return predictions through a Telegram bot.

> This project is experimental. Its predictions are not financial advice.

## Features

- Collects financial statements, growth metrics, key metrics, and financial ratios from FMP.
- Collects historical prices and company information with `yfinance`; uses SPY as the market benchmark.
- Builds a `Buy` label from one-year stock and market returns.
- Trains a stacked classifier using Random Forest, XGBoost, and an MLP, with Logistic Regression as the final estimator.
- Accepts ticker symbols through a Telegram `/predict` conversation.
- Displays predicted tickers with price and analyst target fields when the source data contains them.

## System Architecture

### Data collection and training

1. `DataCollection.py` reads the ticker list and requests company financial data from FMP.
2. It collects stock and SPY price history from Yahoo Finance, then builds feature rows and return fields.
3. `FMP_ML_Test.py` cleans a historical CSV, selects features, trains the ensemble, and saves the model artifacts.

### Telegram prediction flow

1. A user sends `/predict` to the Telegram bot and then enters space-separated ticker symbols.
2. `telegramBot.py` calls `DataCollection.full_run(...)` to fetch and prepare data for those symbols.
3. `Predict.py` loads the feature list, sector classes, and trained model, then classifies the rows.
4. The bot replies with the tickers predicted as buys, or a message when none qualify.

## Model Target

For historical training rows, `DataCollection.py` marks a stock as `Buy` when its following-year percentage return is more than 10 percentage points above the S&P 500 return for the same period:

```text
Stock Change > Market Change + 10
```

The model output reflects this project's training data and preprocessing. It should not be treated as a recommendation or a guarantee of future performance.

## Tech Stack

- Python
- pandas and NumPy
- FMP SDK (`fmpsdk`)
- Yahoo Finance (`yfinance`)
- scikit-learn
- XGBoost
- python-telegram-bot (the code uses the legacy `Updater` and `Filters` interface)
- tqdm, seaborn, Matplotlib, and SciPy

No dependency lockfile or `requirements.txt` is included yet.

## Project Structure

```text
.
|-- DataCollection.py       # Fetches and combines financial and price data
|-- FMP_ML_Test.py          # Cleans training data and trains the classifier
|-- Predict.py              # Loads artifacts and predicts buy labels
|-- telegramBot.py          # Telegram command and conversation handlers
|-- finalized_model.sav     # Serialized trained model
|-- classes.npy             # Sector labels used by the label encoder
|-- colList.txt             # Model input feature names
|-- tickerList.txt          # Ticker symbols for data collection
|-- failedTickerList.txt    # Tickers that previously failed collection
`-- count.txt               # API request counter
```

Several scripts expect these inputs and artifacts inside a directory named `Stock Predictor 2.0/`, but the files in this project are currently at the repository root. See [Data and file paths](#data-and-file-paths) before running the scripts.

## Data and File Paths

The code uses relative paths such as `Stock Predictor 2.0/tickerList.txt`, `Stock Predictor 2.0/FMP_YF_Data_US2.csv`, and `Stock Predictor 2.0/finalized_model.sav`. The expected directory is not present in the current project tree, and the historical CSV files are not included.

Before running the scripts, either:

- create the expected `Stock Predictor 2.0/` directory and place the required data and artifacts there; or
- update the path strings in the scripts to match the project layout.

`FMP_ML_Test.py` needs `FMP_YF_Data_US2.csv` for training. Prediction requires a compatible trained model plus `colList.txt` and `classes.npy`. `DataCollection.py` also expects the ticker list, failed ticker list, and count files at the configured paths.

## Credentials

The current code does not read credentials from environment variables:

- **FMP:** `DataCollection.py` defines `apikeys = []`; provide valid FMP API key(s) before making FMP requests.
- **Telegram:** `telegramBot.py` 

## Run Steps

1. Install Python and the libraries listed under [Tech Stack](#tech-stack). Install a `python-telegram-bot` release that supports the legacy `Updater` and `Filters` API used by `telegramBot.py`, or update the bot to the newer API.
2. Prepare the `Stock Predictor 2.0/` directory and place the required CSV inputs and model artifacts at the paths expected by the scripts.
3. Configure an FMP API key and replace the exposed Telegram token as described above. The source must be updated to read the replacement token securely.
4. To train the model, run `python FMP_ML_Test.py` after placing `FMP_YF_Data_US2.csv` in the expected directory.
5. After resolving the path and startup issues below, start the bot with `python telegramBot.py`.
6. In Telegram, send `/predict`, enter one or more space-separated ticker symbols (for example, `AAPL MSFT`), or send `/cancel` to stop the conversation.
