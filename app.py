"""Smart Food Loss and Demand dashboard.  Run from the project folder: streamlit run app.py"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
HIGH_LOSS = 10  # percent, a project rule (not an official FAO category)

st.set_page_config(page_title="Smart Food Loss and Demand", layout="wide")

needed = [PROCESSED / "fao_countries.csv", PROCESSED / "demand_combined.csv",
          MODELS / "fao_model.pkl", MODELS / "demand_model.pkl"]
missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
if missing:
    st.error("Run the notebooks first. Missing files: " + ", ".join(missing))
    st.stop()


@st.cache_data
def load_fao():
    df = pd.read_csv(PROCESSED / "fao_countries.csv", low_memory=False)
    df["food_supply_stage"] = df["food_supply_stage"].fillna("Not reported")
    df["method_data_collection"] = df["method_data_collection"].fillna("Not specified")
    return df


@st.cache_data
def load_demand():
    return pd.read_csv(PROCESSED / "demand_combined.csv")


@st.cache_resource
def load_model(name):
    return joblib.load(MODELS / name)


def pick(label, df, column):
    """Multiselect filter. Choosing nothing keeps everything."""
    chosen = st.sidebar.multiselect(label, sorted(df[column].dropna().unique()))
    return df[df[column].isin(chosen)] if chosen else df


def download(df, file_name):
    if st.checkbox("Prepare a CSV of the filtered rows"):
        st.download_button("Download CSV", df.to_csv(index=False).encode(), file_name, "text/csv")


def bar(series, title, xlabel):
    fig, ax = plt.subplots(figsize=(10, 6))
    series.sort_values().plot.barh(ax=ax, color="seagreen")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def read_metrics(file_name):
    path = METRICS / file_name
    return pd.read_csv(path) if path.exists() else None


def fao_error():
    """Average error of the saved FAO model on the random and source splits."""
    results = read_metrics("fao_results.csv")
    if results is None:
        return None
    models = results[results["model"] != "Median baseline"]
    best = models[models["split"] == "random"].sort_values("MAE").iloc[0]
    other = models[(models["model"] == best["model"]) & (models["log_target"] == best["log_target"])
                   & (models["split"] == "by source")].iloc[0]
    return best["MAE"], other["MAE"]


def demand_error():
    """Average error of the saved demand model on the test weeks."""
    results = read_metrics("demand_test.csv")
    if results is None:
        return None
    return results[results["model"] != "Median baseline"].iloc[0]["MAE"]


fao = load_fao()
demand = load_demand()
PAGES = ["Overview", "FAO loss: explore", "FAO loss: predict", "Demand: explore", "Demand: predict", "Model results"]
page = st.sidebar.radio("Page", PAGES)
st.title("Smart Food Loss and Demand System")

if page == "Overview":
    st.header("What this project does")
    st.write("Food is lost along the supply chain, and more can be wasted when kitchens prepare more "
             "than customers order. This dashboard looks at both, using two separate datasets.")
    left, right = st.columns(2)
    left.subheader("Food loss (FAO)")
    left.metric("Records", f"{len(fao):,}")
    left.metric("Countries", fao["country"].nunique())
    left.write("**Question:** where is loss highest, and what loss can we expect?")
    right.subheader("Meal demand")
    right.metric("Weekly order records", f"{len(demand):,}")
    right.metric("Meals", demand["meal_id"].nunique())
    right.write("**Question:** how many orders should a centre expect for a meal?")
    st.subheader("How to use it")
    st.markdown("""
- **Explore** pages: filter the data in the sidebar, read the charts and download the rows.
- **Predict** pages: choose the conditions and get an estimate.
- **Model results**: how accurate the models are and where they fail.
""")
    st.info("The two datasets are not linked. The demand data does not record food waste, so "
            "forecasting can help with planning but this project does not measure waste saved.")

elif page == "FAO loss: explore":
    st.header("Food-loss hotspots")
    st.write("A **hotspot** is a country, commodity or stage with a high average reported loss. "
             "Use the sidebar filters to narrow the records. Leaving a filter empty keeps everything.")
    st.sidebar.subheader("Filters")
    view = pick("Country", fao, "country")
    view = pick("Commodity", view, "commodity")
    view = pick("Supply stage", view, "food_supply_stage")
    view = pick("Collection method", view, "method_data_collection")
    low, high = int(fao["year"].min()), int(fao["year"].max())
    years = st.sidebar.slider("Years", low, high, (low, high))
    view = view[view["year"].between(*years)]

    if view.empty:
        st.warning("No records match these filters.")
    else:
        a, b, c = st.columns(3)
        a.metric("Records", f"{len(view):,}")
        b.metric("Average loss", f"{view['loss_percentage'].mean():.2f}%")
        c.metric("Median loss", f"{view['loss_percentage'].median():.2f}%")
        st.caption("Average loss is pulled up by a few very high values. Median loss is the middle "
                   "record, so it shows a more typical case.")

        labels = {"Country": "country", "Commodity": "commodity", "Supply stage": "food_supply_stage",
                  "Collection method": "method_data_collection", "Year": "year"}
        choice = st.selectbox("Rank by", list(labels))
        table = view.groupby(labels[choice])["loss_percentage"].agg(["count", "mean", "median"])
        table = table[table["count"] >= 5].sort_values("mean", ascending=False).round(2)
        if table.empty:
            st.info("No group has at least 5 records.")
        else:
            top = table.iloc[0]
            st.success(f"Highest in this selection: **{table.index[0]}**, average loss "
                       f"**{top['mean']:.2f}%** from {int(top['count'])} records.")
            if top["count"] < 30:
                st.warning("This rests on fewer than 30 records, so treat it with caution.")
            bar(table["mean"].head(15), f"Highest average loss by {choice.lower()}", "Average loss (%)")
            st.caption("Longer bars mean a higher average reported loss. In the table, count is the "
                       "number of records behind each average.")
            st.dataframe(table)
        st.caption("Only groups with at least 5 records are ranked. Averages describe reported records, "
                   "not confirmed causes.")
        st.subheader("Filtered records (first 500)")
        st.dataframe(view.head(500))
        download(view, "fao_filtered.csv")

elif page == "FAO loss: predict":
    st.header("Predict loss percentage")
    st.write("Loss percentage is the share of a commodity that is lost. For example, 5% means about "
             "5 of every 100 kg.")
    left, right = st.columns(2)
    country = left.selectbox("Country", sorted(fao["country"].unique()))
    commodities = sorted(fao.loc[fao["country"] == country, "commodity"].unique())
    commodity = right.selectbox("Commodity", commodities)
    stage = left.selectbox("Supply stage", sorted(fao["food_supply_stage"].unique()))
    method = right.selectbox("Collection method", sorted(fao["method_data_collection"].unique()))
    year = st.slider("Year", int(fao["year"].min()), int(fao["year"].max()), 2020)

    if st.button("Predict loss", type="primary"):
        row = pd.DataFrame([{"country": country, "commodity": commodity, "food_supply_stage": stage,
                             "method_data_collection": method, "year": year}])
        value = float(load_model("fao_model.pkl").predict(row)[0])
        a, b = st.columns(2)
        a.metric("Predicted loss", f"{value:.2f}%")
        b.metric(f"Level ({HIGH_LOSS}% threshold)", "High" if value >= HIGH_LOSS else "Low")
        st.write(f"This means about **{value:.1f} of every 100 units** are expected to be lost.")
        errors = fao_error()
        if errors:
            st.write(f"On familiar sources the model is off by about **{errors[0]:.2f} points** on "
                     f"average. On new sources the error rises to **{errors[1]:.2f} points**.")
        same = fao[(fao["country"] == country) & (fao["commodity"] == commodity)]
        st.write(f"Records for this country and commodity: **{len(same)}**, "
                 f"average loss **{same['loss_percentage'].mean():.2f}%**.")
    st.warning("This estimate is for records similar to those in the data. "
               "The model is not reliable for new data sources.")

elif page == "Demand: explore":
    st.header("Weekly meal orders")
    st.write("Each record is the number of orders for one meal at one centre in one week. "
             "Use the sidebar to focus on a centre, meal, category or period.")
    st.sidebar.subheader("Filters")
    view = pick("Centre", demand, "center_id")
    view = pick("Centre type", view, "center_type")
    view = pick("Meal", view, "meal_id")
    view = pick("Category", view, "category")
    view = pick("Cuisine", view, "cuisine")
    low, high = int(demand["week"].min()), int(demand["week"].max())
    weeks = st.sidebar.slider("Weeks", low, high, (low, high))
    view = view[view["week"].between(*weeks)]

    if view.empty:
        st.warning("No records match these filters.")
    else:
        a, b, c = st.columns(3)
        a.metric("Records", f"{len(view):,}")
        b.metric("Total orders", f"{view['num_orders'].sum():,}")
        c.metric("Median orders", f"{view['num_orders'].median():,.0f}")
        st.subheader("Total orders per week")
        st.line_chart(view.groupby("week")["num_orders"].sum())
        st.caption("Peaks are busy weeks and dips are quiet weeks for the selected records.")
        totals = view.groupby("category")["num_orders"].sum()
        bar(totals, "Total orders by category", "Orders")
        st.success(f"Most ordered category in this selection: **{totals.idxmax()}** "
                   f"({totals.max() / totals.sum():.0%} of orders).")
        st.subheader("Filtered records (first 500)")
        st.dataframe(view.head(500))
        download(view, "demand_filtered.csv")

elif page == "Demand: predict":
    st.header("Forecast weekly orders")
    st.write("Choose a centre and meal, set the price and promotions, and the model estimates the "
             "orders for one week. Checkout price is what the customer pays.")
    left, right = st.columns(2)
    centre_id = left.selectbox("Centre", sorted(demand["center_id"].unique()))
    at_centre = demand[demand["center_id"] == centre_id]
    meal_id = right.selectbox("Meal", sorted(at_centre["meal_id"].unique()))
    pair = at_centre[at_centre["meal_id"] == meal_id].sort_values("week")
    last = pair.iloc[-1]
    st.caption(f"{last['category']} ({last['cuisine']}), centre {last['center_type']}. "
               "Prices start at the latest values for this centre and meal.")
    key = f"{centre_id}-{meal_id}"
    base = left.number_input("Base price", min_value=0.0, value=float(last["base_price"]), key="b" + key)
    checkout = right.number_input("Checkout price", min_value=0.0,
                                  value=float(last["checkout_price"]), key="c" + key)
    email = left.checkbox("Email promotion")
    home = right.checkbox("Featured on homepage")

    if st.button("Forecast orders", type="primary"):
        row = pd.DataFrame([{"center_id": centre_id, "meal_id": meal_id,
                             "center_type": last["center_type"], "category": last["category"],
                             "checkout_price": checkout, "base_price": base,
                             "discount": base - checkout, "emailer_for_promotion": int(email),
                             "homepage_featured": int(home)}])
        value = max(0, round(float(load_model("demand_model.pkl").predict(row)[0])))
        typical = demand["num_orders"].median()
        a, b = st.columns(2)
        a.metric("Forecast orders", f"{value:,}")
        b.metric(f"Demand level (above {typical:,.0f} is high)", "High" if value > typical else "Low")
        error = demand_error()
        if error is not None:
            st.write(f"Across test weeks the model was off by about **{error:.0f} orders** on average. "
                     "The error can be larger for very busy meals.")
        st.write(f"In past weeks this centre and meal averaged **{pair['num_orders'].mean():,.0f} "
                 f"orders**, ranging from {pair['num_orders'].min():,} to {pair['num_orders'].max():,}.")
        st.subheader("Past weekly orders for this centre and meal")
        st.line_chart(pair.set_index("week")["num_orders"])

else:
    st.header("Model results")
    st.markdown("""
- **Median baseline:** always guesses the middle value. A useful model must beat it.
- **MAE:** the average size of a mistake. Lower is better.
- **RMSE:** like MAE, but big mistakes count more. Lower is better.
- **R2:** closer to 1 is better. Below 0 is worse than guessing the average.
- **Log target:** the model learns on a compressed scale, so very large values pull it less.
""")
    sections = [
        ("FAO models", "fao_results.csv", "fao_model_comparison.png",
         "Random split tests familiar sources. By source tests sources the model has never seen. "
         "Compare each model with the median baseline on both."),
        ("Demand models: choosing", "demand_validation.csv", None,
         "These are validation weeks 90-117, used to choose the model."),
        ("Demand model: final test", "demand_test.csv", "demand_actual_vs_forecast.png",
         "Weeks 118-145 were kept for testing. In the graph, the closer the forecast line is to "
         "the actual line, the better. A line that stays below means orders are under-forecast."),
    ]
    for title, table_file, image_file, note in sections:
        st.subheader(title)
        st.write(note)
        results = read_metrics(table_file)
        if results is None:
            st.info(f"{table_file} not found. Run the model notebooks.")
        else:
            st.dataframe(results)
        if image_file and (FIGURES / image_file).exists():
            st.image(str(FIGURES / image_file))
