# Smart Food Loss and Demand System

A data science project that looks at food waste from two sides:

1. **Where is food being lost?** We analyse FAO food loss records and predict loss percentage.
2. **How much food will be ordered?** We forecast weekly meal orders, so food centres can avoid preparing too much.

Both are brought together in one Streamlit dashboard.

Course: Introduction to Data Science (CSC-487), Bahria University Islamabad, Fall 2026.

## Datasets

The two datasets are kept separate because they share no column that could link them.

| Dataset | Files | Size | Source |
|---|---|---|---|
| FAO Food Loss and Waste | `Data.csv` | 33,800 rows, 18 columns | [FAO database](https://www.fao.org/platform-food-losswaste/flw-data/en) |
| Food Demand Forecasting (Genpact) | `train.csv`, `meal_info.csv`, `fulfilment_center_info.csv` | 456,548 orders, 51 meals, 77 centres | Kaggle |

The demand files form a star schema: `train.csv` is the fact table, joined to the meal table on `meal_id` and to the centre table on `center_id`.

## How it works

```mermaid
flowchart TD
    A[FAO food loss data] --> B[Cleaning and EDA]
    B --> C[Random Forest loss model]
    D[Meal demand data: 3 files] --> E[Star schema join and EDA]
    E --> F[Gradient Boosting demand model]
    C --> G[Streamlit dashboard]
    F --> G
```

## Results

### Food loss model: Random Forest with log target

| Test | Average error (MAE, percentage points) | R² |
|---|---|---|
| Random split | 1.64 (median guess: 3.29) | 0.61 |
| Split by source | 4.81 (median guess: 3.76) | -0.15 |

The model is useful for sources similar to those it has seen. It is **not reliable for new sources**.

![FAO model comparison](reports/figures/fao_model_comparison.png)

### Demand model: Gradient Boosting

Tested on weeks 118 to 145, which were not used for training at the time of testing.

| Model | MAE (orders) | RMSE | R² |
|---|---|---|---|
| Median guess | 188.9 | 382.8 | -0.09 |
| Gradient Boosting | 79.4 | 164.0 | 0.80 |

![Actual and forecast weekly orders](reports/figures/demand_actual_vs_forecast.png)

## Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS or Linux
pip install -r requirements.txt
```

## Run

The notebooks create the cleaned data and the models. Run them in this order:

1. `notebooks/01_fao_cleaning_eda.ipynb`
2. `notebooks/02_fao_features_model.ipynb`
3. `notebooks/03_demand_cleaning_eda.ipynb`
4. `notebooks/04_demand_features_model.ipynb`

Then start the dashboard from the project folder:

```bash
streamlit run app.py
```

If a saved model does not load on your computer, run the notebooks again to rebuild it.

## Dashboard pages

- **Overview:** purpose of the project and dataset sizes
- **FAO loss: explore:** filter records, find hotspots and download rows
- **FAO loss: predict:** estimate a loss percentage with a High or Low label
- **Demand: explore:** filter orders by centre, meal, category, cuisine and week
- **Demand: predict:** set price and promotions to forecast a week's orders
- **Model results:** compare models with tables and graphs

## Project structure

```
smart_food_system/
├── app.py                 Streamlit dashboard
├── requirements.txt
├── data/
│   ├── raw/               original files, never edited
│   └── processed/         cleaned files made by the notebooks
├── notebooks/             cleaning, EDA and modelling
├── models/                saved models
└── reports/
    ├── figures/           graphs
    └── metrics/           score tables
```

## Limitations

- The loss model is not reliable for new data sources.
- One source (APHLIS) supplies 58% of the FAO records.
- The demand data records orders, not waste, so waste reduction was not measured.

## Team

- Mahnoor Naseer
- Meerab Aijaz
