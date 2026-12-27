"""Run python train.py <GUVI CSV path or direct CSV URL>."""
import sys
from io import StringIO
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from features import CAT, NUM, TARGET, TerrainTransformer

SEED = 42
OUT = Path("results")


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close("all")


def explore(df, train, report):
    """Report data quality and examine feature relationships on training rows."""
    info = StringIO()
    df.info(buf=info)
    counts = df[TARGET].value_counts()
    report.extend([f"Shape {df.shape}, duplicate rows {df.duplicated().sum()}",
                   info.getvalue(), "Missing values", df.isna().sum(),
                   "Numeric summary", df[NUM].describe().T.to_string(),
                   "Distinct wilderness and soil categories", df[CAT].nunique(),
                   "Cover counts", counts,
                   f"Most frequent class {counts.idxmax()} occurs "
                   f"{counts.max()/counts.min():.2f} times as often as {counts.idxmin()}."])
    counts.plot.bar(title="Forest cover distribution", ylabel="Records")
    save_plot("classes")
    train[NUM].hist(figsize=(15, 10), bins=35)
    save_plot("histograms")
    fig, axes = plt.subplots(5, 2, figsize=(15, 20))
    for col, ax in zip(NUM, axes.flat):
        sns.boxplot(data=train, x=TARGET, y=col, ax=ax, showfliers=False)
        ax.tick_params(axis="x", labelrotation=30)
    save_plot("boxplots")
    corr = train[NUM].corr()
    plt.figure(figsize=(13, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", center=0, cmap="vlag")
    save_plot("correlations")
    pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    if len(pairs):
        pair = pairs.abs().idxmax()
        report.append(f"Strongest linear relationship {pair}, r = {pairs[pair]:.3f}. "
                      "Tree models can learn interactions directly.")


def workflow(model):
    """Refit every learned step independently inside each CV fold."""
    numeric = Pipeline([("median", SimpleImputer(strategy="median")),
                        ("terrain", TerrainTransformer()), ("scale", StandardScaler())])
    categories = Pipeline([("mode", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("numeric", numeric, NUM), ("category", categories, CAT)])
    forest = RandomForestClassifier(n_estimators=24, max_depth=14, random_state=SEED, n_jobs=4)
    return Pipeline([("prepare", prep), ("balance", RandomOverSampler(random_state=SEED)),
                     ("select", SelectFromModel(forest, threshold="0.1*mean")),
                     ("model", model)])


def evaluate(pipe, X, y, labels, name, report):
    pred = pipe.predict(X)
    score = accuracy_score(y, pred)
    report.extend([f"{name} accuracy {score:.4%}",
                   classification_report(y, pred, target_names=labels, zero_division=0, digits=4)])
    _, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=labels,
                                           xticks_rotation=45, ax=ax, cmap="Greens", values_format="d")
    ax.set_title(name)
    save_plot(name.replace(" ", "_"))
    return score


def skewness_report(fit, numeric):
    """Compare training distributions before scaling using the fitted cleaning steps."""
    raw = numeric["median"].transform(fit[NUM])
    terrain = numeric["terrain"]
    cleaned = terrain.transform(raw)
    table = pd.DataFrame({
        "Before": pd.DataFrame(raw, columns=NUM).skew(),
        "After": pd.DataFrame(cleaned, columns=NUM).skew(),
        "Signed log applied": terrain.log_,
    })
    return "Training skewness before and after outlier and skew treatment\n" + table.round(3).to_string()


def train(df):
    """Compare on validation data, tune on development folds and score the final holdout."""
    OUT.mkdir(exist_ok=True)
    report = []
    # Keep identical observations from crossing split boundaries.
    data = df.dropna(subset=[TARGET]).drop_duplicates()
    dev, test = train_test_split(data, test_size=.2, stratify=data[TARGET], random_state=SEED)
    fit, valid = train_test_split(dev, test_size=.25, stratify=dev[TARGET], random_state=SEED)
    explore(df, fit, report)
    encoder = LabelEncoder().fit(fit[TARGET])
    labels = encoder.classes_.astype(str)
    columns = NUM + CAT
    models = {
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=4), "max_features", ["sqrt", .5]),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), "min_samples_leaf", [1, 4]),
        "Logistic Regression": (LogisticRegression(max_iter=1500, tol=.002, random_state=SEED), "C", [1., 10.]),
        "KNN": (KNeighborsClassifier(n_jobs=4), "n_neighbors", [3, 5, 9]),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=4), "max_depth", [6, 9]),
    }
    scores = {}
    report.append(f"Stratified training / validation / test sizes {len(fit)} / {len(valid)} / {len(test)}")
    # An identity last step lets all five classifiers share the same selected training matrix.
    pipe = workflow(StandardScaler(with_mean=False, with_std=False))
    transformed = pipe.fit_transform(fit[columns], encoder.transform(fit[TARGET]))
    balanced_y = encoder.transform(fit[TARGET])[pipe["balance"].sample_indices_]
    for name, (model, _, _) in models.items():
        print(name, flush=True)
        pipe.set_params(model=model.fit(transformed, balanced_y))
        scores[name] = evaluate(pipe, valid[columns], encoder.transform(valid[TARGET]),
                                labels, name, report)
        if name == "Random Forest":
            prep = pipe["prepare"]
            clean = prep.named_transformers_["numeric"]["terrain"]
            names = prep.get_feature_names_out()
            importance = pd.Series(pipe["select"].estimator_.feature_importances_, index=names)
            importance.sort_values().plot.barh(figsize=(10, max(6, len(names)*.26)),
                                               title="Baseline random forest importance")
            save_plot("importance")
            report.extend(["Training IQR flags (elevation retained without clipping)", pd.Series(clean.outliers_, index=NUM),
                           skewness_report(fit, prep.named_transformers_["numeric"]),
                           "Leading predictors", importance.nlargest(5),
                           "Removed below 10% of mean importance", names[~pipe["select"].get_support()]])
    del pipe, transformed
    pd.Series(scores).plot.barh(title="Validation accuracy", xlim=(0, 1))
    save_plot("accuracy")
    winner = max(scores, key=scores.get)
    model, param, values = models[winner]
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    search = GridSearchCV(workflow(model), {"model__" + param: values}, cv=cv, scoring="accuracy")
    print("Tuning", winner, scores, flush=True)
    search.fit(dev[columns], encoder.transform(dev[TARGET]))
    best = search.best_estimator_
    report.append(f"{winner} led validation at {scores[winner]:.2%}. "
                  f"Best settings {search.best_params_}, mean CV accuracy {search.best_score_:.2%}.")
    evaluate(best, test[columns], encoder.transform(test[TARGET]), labels, "Final holdout", report)
    options = {c: sorted(dev[c].dropna().unique().tolist()) for c in CAT}
    # Use a real observation near the median elevation of the most common area/soil pair.
    pair = dev.groupby(CAT).size().idxmax()
    group = dev.loc[dev[CAT].eq(list(pair)).all(axis=1), columns].dropna()
    default_row = (group.Elevation - group.Elevation.median()).abs().idxmin()
    joblib.dump(dict(model=best, target=encoder, options=options, defaults=group.loc[default_row].to_dict()),
                "ecotype.pkl", compress=3)
    (OUT / "summary.txt").write_text("\n\n".join(map(str, report)), encoding="utf8")


if __name__ == "__main__":
    frame = pd.read_csv(sys.argv[1])
    frame.columns = frame.columns.str.strip()
    if frame.shape != (145890, 13) or set(frame) != set(NUM + CAT + [TARGET]):
        raise ValueError("Expected the GUVI 145,890 x 13 forest cover CSV with the specified headers.")
    if frame[TARGET].nunique() != 7:
        raise ValueError("Expected seven cover types.")
    train(frame)

