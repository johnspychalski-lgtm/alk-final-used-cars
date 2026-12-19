"""app.py - our final project website: used Toyota Yaris and Corolla offers from otomoto.pl.

The six sections are the six parts of our 10-minute presentation - we present from top to bottom.
Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import FEATURES, TARGET, load_data

st.set_page_config(page_title="Used cars: is this offer a good deal?", page_icon="🚗")


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # train the models ONCE
def train_models(data):
    # the same split as in keras_part.ipynb: 75% to learn, 25% to test, random_state=0
    X_train, X_test, y_train, y_test = train_test_split(data[FEATURES], data[TARGET], test_size=0.25, random_state=0)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)          # "always guess the mean price"
    linear = LinearRegression().fit(X_train, y_train)
    # MLP = a small neural network. It needs scaling: StandardScaler gives every column mean 0 and std 1
    mlp = make_pipeline(StandardScaler(),
                        MLPRegressor(hidden_layer_sizes=(32, 16), learning_rate_init=0.01,
                                     max_iter=5000, random_state=0)).fit(X_train, y_train)
    return baseline, linear, mlp, X_test, y_test


data = get_data()

st.title("🚗 Used Toyotas: is this offer a good deal?")
st.caption("Final project · Introduction to Python and ML · ALK · Team: Lena, Janek, Zuza")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** What makes the price of a used Toyota Yaris or Toyota Corolla higher or lower,
and can we spot an offer that is too expensive?

**What we expected (our hypothesis, written in the README before we collected the data):**
- Price goes down with age and with mileage. We think **mileage matters more than age**.
- A Corolla is more expensive than a Yaris of the same age and mileage.
- Hybrids are more expensive than petrol cars of the same age.
- Damaged cars are much cheaper.
- An automatic gearbox adds to the price.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown("""
- **Source:** used car offers on **otomoto.pl**, picked by hand on **19.12.2026** (no scraper).
- **Rule:** one production year at a time, from **2004 to 2026**, the newest used offers in order:
  5 to 6 offers per year, **60 Yaris + 60 Corolla**.
- We copied every value **exactly as the site shows it** (`"45 900 zł"`, `"148 000 km"`) and cleaned it in `tools.py`.

**Problems we found and fixed in `load_data()`:**
- Prices, mileage, engine and power were **text** → we turned them into numbers.
- The same engine is written in different ways (**1 296, 1 298, 1 299, 1 300 cm3** are all a 1.3) → we round to litres.
- One offer had **no power (KM)** → we filled it with the median power of cars with the same engine.
- While collecting, two offers were **pasted twice** (we caught it and replaced them) → `load_data()` still removes any duplicates by `offer_id`, just in case.
- Only 2 cars run on **Benzyna+LPG** → too few for their own group, so we count them as petrol.
""")
st.write(f"**{len(data)} offers** after cleaning, {data.shape[1]} columns")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.subheader("Descriptive statistics")
st.dataframe(data[[TARGET, "age", "mileage_km", "power_hp"]].describe().round(0))   # mean, std, median (50%)...

# chart 1: a scatter plot that changes with a widget
st.subheader("Price vs ...")
x_labels = {"mileage_km": "Mileage (km)", "age": "Age (years)", "power_hp": "Power (KM)"}   # mileage first: our main question
column = st.selectbox("Choose what to put on the x-axis", list(x_labels), format_func=lambda c: x_labels[c])
fig, ax = plt.subplots()
for model_name, color in [("Yaris", "tab:blue"), ("Corolla", "tab:orange")]:
    cars = data[data["model"] == model_name]
    ax.scatter(cars[column], cars[TARGET], alpha=0.6, color=color, label=model_name)
ax.set_xlabel(x_labels[column])
ax.set_ylabel("Price (PLN)")
ax.set_title(f"Price vs {x_labels[column].lower()}")
ax.legend()
st.pyplot(fig)

# chart 2: price by fuel type
fuel_order = ["Benzyna", "Diesel", "Hybryda"]
fig, ax = plt.subplots()
ax.boxplot([data[data["fuel_group"] == fuel][TARGET] for fuel in fuel_order], tick_labels=fuel_order)
ax.set_xlabel("Fuel type")
ax.set_ylabel("Price (PLN)")
ax.set_title("Price by fuel type")
st.pyplot(fig)

# chart 3: average price for each production year
mean_by_year = data.groupby(["year", "model"])[TARGET].mean().unstack()
fig, ax = plt.subplots()
ax.plot(mean_by_year.index, mean_by_year["Yaris"], "o-", label="Yaris")
ax.plot(mean_by_year.index, mean_by_year["Corolla"], "o-", label="Corolla")
ax.set_xlabel("Production year")
ax.set_ylabel("Average price (PLN)")
ax.set_title("Average price by production year")
ax.legend()
st.pyplot(fig)

# the statistical tests
st.subheader("Statistical tests")
petrol = data[data["fuel_group"] == "Benzyna"][TARGET]
hybrid = data[data["fuel_group"] == "Hybryda"][TARGET]
t_result = stats.ttest_ind(hybrid, petrol, equal_var=False)       # Welch's t-test: the groups have different sizes and spreads

new_cars = data[data["year"] >= 2019]                              # only years where both fuels exist
new_petrol = new_cars[new_cars["fuel_group"] == "Benzyna"][TARGET]
new_hybrid = new_cars[new_cars["fuel_group"] == "Hybryda"][TARGET]
t_new = stats.ttest_ind(new_hybrid, new_petrol, equal_var=False)

anova = stats.f_oneway(*[data[data["fuel_group"] == fuel][TARGET] for fuel in fuel_order])   # 3 groups -> ANOVA

r_mileage = stats.pearsonr(data["mileage_km"], data[TARGET])
r_age = stats.pearsonr(data["age"], data[TARGET])

st.markdown(f"""
**1. t-test: hybrid vs petrol.** H₀: the mean price of hybrids and petrol cars is the same.
Hybrids: **{hybrid.mean():,.0f} PLN** on average ({len(hybrid)} cars), petrol: **{petrol.mean():,.0f} PLN** ({len(petrol)} cars).
p-value = **{t_result.pvalue:.2g}** → we reject H₀: hybrids are more expensive.

⚠️ But hybrids are much **newer** (average age {data[data['fuel_group'] == 'Hybryda']['age'].mean():.0f} years vs
{data[data['fuel_group'] == 'Benzyna']['age'].mean():.0f} for petrol). So we repeated the test **only for cars from 2019 or newer**:
hybrids **{new_hybrid.mean():,.0f} PLN** ({len(new_hybrid)} cars) vs petrol **{new_petrol.mean():,.0f} PLN** ({len(new_petrol)} cars),
p-value = **{t_new.pvalue:.2g}** → even among cars of a similar age, hybrids cost more.

**2. ANOVA: petrol vs diesel vs hybrid.** H₀: the mean price is the same for all three fuel types.
p-value = **{anova.pvalue:.2g}** → at least one fuel type has a different mean price (the hybrids, see the box plot).
Careful: only {(data['fuel_group'] == 'Diesel').sum()} diesels, so the diesel group is small.

**3. Correlation.** H₀: price and mileage are not correlated.
r(price, mileage) = **{r_mileage.statistic:.2f}** (p = {r_mileage.pvalue:.1g}),
r(price, age) = **{r_age.statistic:.2f}** (p = {r_age.pvalue:.1g}).
In plain words: more km means a lower price, but **age is connected with the price much more strongly than mileage**.
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
baseline, linear, mlp, X_test, y_test = train_models(data)
mae_baseline = mean_absolute_error(y_test, baseline.predict(X_test))
mae_linear = mean_absolute_error(y_test, linear.predict(X_test))
mae_mlp = mean_absolute_error(y_test, mlp.predict(X_test))

col1, col2, col3 = st.columns(3)
col1.metric("Baseline: always the mean", f"{mae_baseline:,.0f} PLN")
col2.metric("Linear regression", f"{mae_linear:,.0f} PLN")
col3.metric("MLP network (scaled)", f"{mae_mlp:,.0f} PLN")
st.markdown(f"""
**Metric: MAE** = the average error in PLN on the 25% test cars the models never saw.
Inputs: {", ".join(f"`{f}`" for f in FEATURES)}.

- The **baseline** guesses the mean price for every car and is wrong by about **{mae_baseline:,.0f} PLN**.
- **Linear regression** cuts that to **{mae_linear:,.0f} PLN**. For a car that costs 40 000 PLN that is still about
  {mae_linear / 40000:.0%} off.
- The **MLP** is best with **{mae_mlp:,.0f} PLN** (about {mae_mlp / 40000:.0%} of 40 000 PLN). It can learn curves,
  e.g. that a car loses value fast in its first years and slowly later. A straight line cannot.
""")

st.subheader("What the linear regression learned")
coefficients = dict(zip(FEATURES, linear.coef_))
st.markdown(f"""
- every **10 000 km more**: {coefficients['mileage_km'] * 10000:,.0f} PLN
- every **year older**: {coefficients['age']:,.0f} PLN
- every **1 KM more power**: {coefficients['power_hp']:+,.0f} PLN
- **Corolla** instead of Yaris: {coefficients['is_corolla']:+,.0f} PLN
- **hybrid**: {coefficients['is_hybrid']:+,.0f} PLN
- **automatic gearbox**: {coefficients['is_automatic']:+,.0f} PLN
- **damaged**: {coefficients['is_damaged']:+,.0f} PLN (only 4 damaged cars, so we don't trust this number much)
""")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2, col3 = st.columns(3)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:,.0f} PLN")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:,.0f} PLN")
    col3.metric(f"LinearRegression: {metric}", f"{keras_results['linear_score']:,.0f} PLN")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown(keras_results["comment"])
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself: is this offer a good deal?")
st.markdown("Describe a car from otomoto and type its asking price. Our MLP model says what it should cost.")
col1, col2 = st.columns(2)
model_choice = col1.selectbox("Model", ["Yaris", "Corolla"])
year = col1.slider("Production year", 2004, 2026, 2018)
mileage = col1.slider("Mileage (km)", 0, 350000, 120000, step=5000)
power = col1.slider("Power (KM)", 60, 200, 100)
fuel = col2.selectbox("Fuel", ["Benzyna", "Hybryda", "Diesel"])
gearbox = col2.selectbox("Gearbox", ["Manualna", "Automatyczna"])
damaged = col2.checkbox("Damaged (Uszkodzony)")
asking_price = col2.number_input("Asking price (PLN)", min_value=1000, max_value=300000, value=45000, step=500)

new_row = data[FEATURES].head(1).copy()                           # a table with ONE row and the right columns...
new_row["age"] = 2026 - year                                      # ...filled with the visitor's values
new_row["mileage_km"] = mileage
new_row["power_hp"] = power
new_row["is_corolla"] = int(model_choice == "Corolla")
new_row["is_hybrid"] = int(fuel == "Hybryda")
new_row["is_automatic"] = int(gearbox == "Automatyczna")
new_row["is_damaged"] = int(damaged)

predicted = max(mlp.predict(new_row)[0], 1000)                    # never below 1 000 PLN (very old cars can get close to 0)
difference = (asking_price - predicted) / predicted                  # +0.20 = 20% more than the model says
st.metric("The model says this car is worth", f"{predicted:,.0f} PLN")
if difference > 0.15:
    st.error(f"This offer is **{difference:.0%} too expensive**.")
elif difference < -0.15:
    st.success(f"This offer is **{-difference:.0%} cheaper** than the model expects: a good deal (or check why it is so cheap!).")
else:
    st.info(f"This offer is a **fair price** ({difference:+.0%} from the model).")
st.caption(f"Our model is wrong by about {mae_mlp:,.0f} PLN on average, so we only call an offer too expensive "
           "or a good deal when it is more than 15% away from the prediction.")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:**
  - The **asking price is not the selling price**. People often sell for less.
  - Only **120 offers** from **one day** and only **2 models**, so the results are only for Yaris and Corolla.
  - **Hybrids are almost all new and diesels almost all old**, so fuel and age are mixed up in the data.
  - Only **4 damaged cars**: too few to say how much damage costs.
  - **Are very cheap offers real?** Our cheapest car is a 2004 Yaris for **3 000 PLN** with 218 669 km. We looked at the listing:
    it is a real offer, just a very old car at the bottom of the market, so we kept it.
  - Sellers make mistakes: one 1.3 Yaris says **74 KM** (others say ~100 KM), and one 2006 Corolla has **224 KM** for 41 000 PLN (probably tuned).
- **Limitations of our model:**
  - The linear regression can predict a **negative price** for a very old car with very high mileage (a straight line never stops going down).
  - Things that matter a lot are missing: the car's condition, the equipment, the accident history, the city.
- **What surprised us:** we expected mileage to matter more than age, but it was the other way round.
  Age is much more strongly connected with the price (r = −0.89 vs −0.67).
  Also, the MLP **without scaling** was worse than the baseline: scaling really matters.
- **What the AI got wrong (and how we noticed):** when the AI typed prices into our sheet, prices under 10 000 came out as
  "3000 zł" instead of "3 000 zł" like on otomoto. We saw it when we compared the first old cars with the listings, and fixed it.
- **With more time we would:** collect more offers (and more damaged and diesel cars), add the equipment and the city,
  and compare asking prices with real selling prices.
""")
