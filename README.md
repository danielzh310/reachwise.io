# Reachwise Education Matcher

Internal Streamlit MVP for matching and ranking elementary, middle, high school, and college options using U.S. News-style school data.

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Data

The app runs immediately from `data/sample_schools.csv`.

To connect an API feed, set these environment variables before launching:

```powershell
$env:USNEWS_API_URL="https://your-us-news-data-endpoint.example/schools"
$env:USNEWS_API_KEY="your-key"
streamlit run app.py
```

Because a stable public U.S. News education API is not currently documented, `services/usnews_client.py` treats the API shape as configurable and normalizes common response structures. Replace or extend `normalize_api_school()` when your licensed/internal endpoint schema is available.

## Public Page Import

`data_ingestion/public_page_importer.py` is an optional review workflow for public ranking pages. It is intentionally separate from the Streamlit app: it checks `robots.txt`, uses a descriptive user agent, caches fetched pages, waits between requests, and writes a CSV for manual review.

Example:

```powershell
python -m data_ingestion.public_page_importer `
  "https://example.com/public-ranking-page" `
  --school-type college `
  --state CA `
  --output data/public_page_import.csv
```

Use this only for pages you are allowed to collect and reuse. It does not bypass logins, paywalls, robots restrictions, anti-bot systems, or licensing requirements. If you obtain licensed U.S. News exports, prefer importing those directly into the app schema.

## MVP Features

- Four school levels: elementary, middle, high school, college
- Dynamic filters by school type
- Five-year trend-adjusted scoring using ranking history, score history, and category metrics
- Fit explanations such as stability, improving trend, geographic fit, and college safety/target/reach
- Contact details hidden until a school detail expander is opened
