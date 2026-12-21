import ast

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")

FEATURES = ["budget", "popularity", "runtime", "vote_average"]


# ---------------------------------------------------------------- data
@st.cache_data
def load_data():
    df = pd.read_csv("movies.csv")
    # Drop rows with missing/zero budget or revenue (none in this file, but safe)
    df = df.dropna(subset=["budget", "revenue"])
    df = df[(df["budget"] > 0) & (df["revenue"] > 0)].copy()
    df["success"] = (df["revenue"] > df["budget"]).astype(int)
    df["genre_list"] = df["genres"].apply(
        lambda s: [d["name"] for d in ast.literal_eval(s)] or ["Unknown"]
    )
    df["genre"] = df["genre_list"].str[0]  # main genre, used by the model
    return df


@st.cache_resource
def train_model(_df):
    X = pd.get_dummies(_df[FEATURES + ["genre"]], columns=["genre"])
    y = _df["success"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced", min_samples_leaf=5
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "baseline": y_test.mean(),
        "cm": confusion_matrix(y_test, pred),
    }
    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    return model, list(X.columns), metrics, importance


df = load_data()
model, model_columns, metrics, importance = train_model(df)

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎬 MovieIQ filters")
all_genres = sorted({g for gl in df["genre_list"] for g in gl})
chosen_genres = st.sidebar.multiselect("Genre", all_genres, default=all_genres)
min_vote = st.sidebar.slider(
    "Minimum vote average",
    float(df["vote_average"].min()),
    float(df["vote_average"].max()),
    float(df["vote_average"].min()),
    step=0.1,
)

filtered = df[
    df["genre_list"].apply(lambda gl: any(g in chosen_genres for g in gl))
    & (df["vote_average"] >= min_vote)
]

st.title("🎬 MovieIQ: Predicting Film Success")
st.caption("A movie is successful when revenue > budget.")

if filtered.empty:
    st.warning("No movies match these filters. Widen the genre selection or lower the vote average.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Movies shown", f"{len(filtered):,}")
c2.metric("Success rate", f"{filtered['success'].mean():.1%}")
c3.metric("Average vote", f"{filtered['vote_average'].mean():.2f}")

tab_eda, tab_stats, tab_model, tab_predict = st.tabs(
    ["📊 EDA", "🧪 Statistical tests", "🤖 Model", "🔮 Predict a movie"]
)

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader("Budget vs revenue")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(data=filtered, x="budget", y="revenue", hue="success", alpha=0.5, ax=ax)
    lo, hi = filtered["budget"].min(), filtered["budget"].max()
    ax.plot([lo, hi], [lo, hi], "k--", label="revenue = budget")
    ax.legend()
    st.pyplot(fig)
    st.caption(
        f"Correlation between budget and revenue: {filtered['budget'].corr(filtered['revenue']):.2f}. "
        "Points above the dashed line are successes."
    )

    st.subheader("Genre trends")
    exploded = filtered.explode("genre_list")
    gstats = (
        exploded.groupby("genre_list")["success"]
        .agg(count="count", success_rate="mean")
        .sort_values("count", ascending=False)
    )
    col_a, col_b = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=gstats["count"], y=gstats.index, color="steelblue", ax=ax)
    ax.set_title("Movies per genre")
    ax.set_ylabel("")
    col_a.pyplot(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    g2 = gstats.sort_values("success_rate", ascending=False)
    sns.barplot(x=g2["success_rate"], y=g2.index, color="seagreen", ax=ax)
    ax.set_title("Success rate by genre")
    ax.set_ylabel("")
    col_b.pyplot(fig)

    st.subheader("Popularity, runtime and vote average vs success")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, col in zip(axes, ["popularity", "runtime", "vote_average"]):
        sns.boxplot(data=filtered, x="success", y=col, ax=a)
        a.set_title(col)
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        filtered[["budget", "revenue", "popularity", "runtime", "vote_average", "success"]].corr(),
        annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
    )
    st.pyplot(fig)
    st.caption(
        "Budget and revenue are strongly correlated. Revenue is excluded from the model "
        "because success is defined from it (data leakage)."
    )

# ---------------------------------------------------------------- statistical tests
with tab_stats:
    st.caption("Tests run on the currently filtered movies. Significance threshold: α = 0.05.")

    st.subheader("T-test: does a feature differ between successful and failed movies?")
    st.markdown(
        "**H0:** the mean is the same for successful and unsuccessful movies. "
        "**H1:** the means differ."
    )
    rows = []
    for col in ["popularity", "vote_average", "runtime"]:
        a = filtered.loc[filtered["success"] == 1, col]
        b = filtered.loc[filtered["success"] == 0, col]
        if len(a) > 1 and len(b) > 1:
            t, p = stats.ttest_ind(a, b, equal_var=False)
            rows.append(
                {
                    "feature": col,
                    "mean (success)": round(a.mean(), 2),
                    "mean (fail)": round(b.mean(), 2),
                    "t": round(t, 3),
                    "p-value": round(p, 4),
                    "significant at 0.05": "Yes" if p < 0.05 else "No",
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Not enough successful and failed movies in this selection to run a t-test.")

    st.subheader("Chi-square test: is genre associated with success?")
    st.markdown("**H0:** genre and success are independent. **H1:** they are associated.")
    table = pd.crosstab(filtered["genre"], filtered["success"])
    if table.shape[0] > 1 and table.shape[1] > 1:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        st.write(f"chi-square = {chi2:.3f}, degrees of freedom = {dof}, **p-value = {p:.4f}**")
        if p < 0.05:
            st.success("p < 0.05: reject H0. Genre is associated with success.")
        else:
            st.info("p ≥ 0.05: fail to reject H0. No evidence that genre is associated with success.")
        st.dataframe(table.rename(columns={0: "Failed", 1: "Succeeded"}))
    else:
        st.info("Select at least two genres, with both outcomes present, to run the chi-square test.")

    with st.expander("What does a p-value mean?"):
        st.write(
            "If there were really no effect, the p-value is how likely we'd be to see a difference "
            "at least this large by random chance. A small p-value (below 0.05) means the result "
            "would be surprising under 'no effect'. It does not say how big or important the effect is."
        )

# ---------------------------------------------------------------- model
with tab_model:
    st.subheader("Random Forest performance (20% held-out test set, all movies)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['precision']:.3f}")
    m3.metric("Recall", f"{metrics['recall']:.3f}")
    m4.metric("Always-guess-success baseline", f"{metrics['baseline']:.3f}")

    col_a, col_b = st.columns(2)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(
        metrics["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Fail", "Success"], yticklabels=["Fail", "Success"], ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    col_a.pyplot(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    top = importance.head(8).sort_values()
    ax.barh(top.index, top.values, color="darkorange")
    ax.set_title("Feature importance")
    col_b.pyplot(fig)

    st.info(
        "The model does not beat the simple baseline of always predicting success. "
        "In this dataset, popularity, runtime, vote average and genre carry little signal about success."
    )

# ---------------------------------------------------------------- predict
with tab_predict:
    st.subheader("Enter a movie's details")
    with st.form("predict_form"):
        f1, f2 = st.columns(2)
        budget = f1.number_input(
            "Budget ($)", min_value=1_000_000, max_value=500_000_000, value=100_000_000, step=1_000_000
        )
        popularity = f1.slider("Popularity", 0.0, 100.0, 50.0)
        runtime = f2.slider("Runtime (minutes)", 60, 200, 120)
        vote_average = f2.slider("Vote average", 1.0, 10.0, 6.0, step=0.1)
        genre = st.selectbox("Main genre", sorted(df["genre"].unique()))
        go = st.form_submit_button("Predict")

    if go:
        row = pd.DataFrame(
            [{"budget": budget, "popularity": popularity, "runtime": runtime, "vote_average": vote_average}]
        )
        row["genre"] = genre
        row = pd.get_dummies(row, columns=["genre"]).reindex(columns=model_columns, fill_value=0)
        prob = model.predict_proba(row)[0][1]
        if model.predict(row)[0] == 1:
            st.success(f"Prediction: SUCCESS (estimated probability {prob:.0%})")
        else:
            st.error(f"Prediction: NOT SUCCESS (estimated probability of success {prob:.0%})")
        st.warning(
            "Use with caution: this model is no more accurate than always guessing 'success', "
            "so treat the result as a demonstration, not a business decision."
        )
