# EventLens · Flask Analytics Dashboard

A sleek analytics dashboard for your `events.csv` e-commerce data.

## Features
- **Overview** – KPI cards (total events, unique visitors, items, conversion rate)
- **Charts** – Event distribution, daily time series, top viewed items, hourly patterns, correlation heatmap
- **Recommender** – Live item-based collaborative filtering for any visitor
- **Data Explorer** – Paginated, searchable table of raw events

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your events.csv in the same directory as app.py

# 3. Run
python app.py

# 4. Open http://localhost:5000
```

## Custom CSV path

```bash
EVENTS_CSV=/path/to/your/events.csv python app.py
```

## Expected CSV columns
| Column | Type | Notes |
|---|---|---|
| timestamp | int (ms epoch) | Will be converted to datetime |
| visitorid | int | |
| event | str | view / addtocart / transaction |
| itemid | int | |
| transactionid | float/int | NaN = no transaction |
