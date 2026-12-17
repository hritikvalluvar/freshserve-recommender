# freshserve-recommender

A FastAPI service that suggests products to add to a basket, built for a small food-ordering platform. It learns
from past orders which products are bought together, and blends that with product categories so that new or rarely
bought items still get sensible suggestions.

## How it scores

On startup the service reads every past order line from PostgreSQL and builds one score per pair of products:

```
score(a, b) = 0.7 × co-occurrence(a, b) + 0.3 × same-category(a, b)
```

- **Co-occurrence**: how many orders contained both products, log-scaled (`log1p`) so a few very popular pairs don't
  dominate, then normalised to 0–1.
- **Same category**: 1 if both products belong to the same category (batter, idli, curry, chutney, masala), else 0.

For a basket, the scores of every item in it are summed per candidate product; items already in the basket are
removed and the top *n* are returned.

## API

`POST /recommend`

```json
{ "order_items": ["Idli/Dosa Batter", "Sambar"], "top_n": 3 }
```

```json
{ "recommendations": { "Peanut Chutney": 1.12, "Onion Chutney": 0.94, "Ragi Batter": 0.30 } }
```

(Scores above are illustrative.) Unknown product names are ignored; a basket with no known products returns an empty result.

## Run

```bash
pip install -r requirements.txt
export DB_URL=postgresql://user:pass@host:5432/db   # needs customer_orderitem + customer_product tables
uvicorn main:app --reload
```

Scores are computed once at startup, so restart the service to pick up new orders.
`render.yaml` deploys it as a Render web service.

## Stack

Python · FastAPI · pandas · NumPy · asyncpg · PostgreSQL
