"""Build the final confirmed March 2025 RTO submission.

Best confirmed public leaderboard score: 90.55.
Final selected candidate: candidate_public9055_transition_shape_blend_w30.csv.

The script keeps the trusted 90.51 anchor forecast intact and applies only a
small residual feature correction with alpha=0.05. It then adds a conservative
scale-preserving transition-shape model trained on all historical monthly
transitions and blended at weight 0.30. Larger replacement models, rolling
residual corrections, and broader scale changes underperformed on the public
leaderboard, so this final path changes only the store-level ranking while
preserving the trusted global level.
"""

import calendar
import argparse
import shutil
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder


warnings.filterwarnings("ignore")


@dataclass(frozen=True)
class Config:
    train_path: str = "train_2.csv"
    output_path: str = "candidate_public9055_transition_shape_blend_w30.csv"
    test_copy_path: str = "test.csv"
    target_year: int = 2025
    target_month: int = 3
    blend_weight: float = 0.45
    catboost_share: float = 0.70
    hgb_iterations: int = 300
    catboost_iterations: int = 400
    residual_alpha: float = 0.05
    residual_iterations: int = 250
    residual_seeds: tuple = (3001, 3002, 3003, 3004, 3005)
    transition_blend_weight: float = 0.30
    transition_iterations: int = 450
    transition_seeds: tuple = (7101, 7102, 7103)
    transition_use_group_priors: bool = False
    random_state: int = 2026
    sample_stores: int | None = None


def load_training_data(path):
    train = pd.read_csv(path)
    year_col = train.columns[1]
    month_col = train.columns[2]
    target_col = train.columns[-1]
    train = train.sort_values(["new_id", year_col, month_col])
    return train, year_col, month_col, target_col


def apply_store_sample(train, sample_stores):
    if sample_stores is None:
        return train
    keep_ids = sorted(train["new_id"].drop_duplicates().head(sample_stores))
    return train[train["new_id"].isin(keep_ids)].copy()


def make_wide_tables(train, year_col, month_col, target_col):
    static_cols = list(train.columns[7:-1])
    dynamic_cols = list(train.columns[3:7])

    static = train.groupby("new_id").first()[static_cols]
    sales = train.pivot(index="new_id", columns=[year_col, month_col], values=target_col)
    sales = sales.sort_index(axis=1)
    dynamic = {
        col: train.pivot(index="new_id", columns=[year_col, month_col], values=col).sort_index(axis=1)
        for col in dynamic_cols
    }
    return static, static_cols, dynamic, dynamic_cols, sales


def build_ratio_model_frame(static, sales, dates, target_dates, missing_target=False):
    rows = []
    targets = []
    bases = []

    def previous_date(date, lag=1):
        if missing_target:
            anchor = dates[-1]
            idx = dates.index(anchor) - (lag - 1)
        else:
            idx = dates.index(date) - lag
        return dates[idx] if idx >= 0 else None

    for date in target_dates:
        prev = previous_date(date, 1)
        year, month = date
        prev_year, prev_month = prev

        frame = static.copy()
        frame["month"] = month
        frame["year"] = year
        frame["t"] = (year - 2023) * 12 + month
        frame["days"] = calendar.monthrange(year, month)[1]
        frame["prev_days"] = calendar.monthrange(prev_year, prev_month)[1]
        frame["day_ratio"] = frame["days"] / frame["prev_days"]

        for lag in [1, 2, 3, 6, 12, 13, 14]:
            lag_date = previous_date(date, lag)
            value = sales[lag_date] if lag_date in sales.columns else np.nan
            frame[f"loglag{lag}"] = np.log1p(value)

        for left, right in [(1, 2), (1, 12), (2, 13), (12, 13), (13, 14)]:
            left_date = previous_date(date, left)
            right_date = previous_date(date, right)
            if left_date in sales.columns and right_date in sales.columns:
                frame[f"rat{left}_{right}"] = sales[left_date] / sales[right_date]
            else:
                frame[f"rat{left}_{right}"] = np.nan

        rows.append(frame)
        bases.append(sales[prev])
        if not missing_target:
            targets.append(np.log(sales[date] / sales[prev]))

    x = pd.concat(rows).reset_index(drop=True)
    y = pd.concat(targets).reset_index(drop=True) if targets else None
    base = pd.concat(bases).reset_index(drop=True)
    return x, y, base


def categorical_columns(static_cols, train):
    return [col for col in static_cols if train[col].dtype == "object"]


def finite_ratio(num, den):
    return num / den.replace(0, np.nan)


def shift_month(date, delta):
    year, month = date
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def previous_month(date, lag=1):
    return shift_month(date, -lag)


def fit_generic_ratio_model(train, static_cols, static, sales, random_state):
    dates = list(sales.columns)
    x_train, y_train, _ = build_ratio_model_frame(static, sales, dates, dates[1:])
    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_columns(static_cols, train),
            )
        ],
        remainder="passthrough",
    )
    model = make_pipeline(
        preprocessor,
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=0.1,
            random_state=random_state,
        ),
    )
    model.fit(x_train, y_train)
    return model


def original_blend_prediction(train, static_cols, static, sales, target_date, random_state):
    dates = list(sales.columns)
    ratio_model = fit_generic_ratio_model(train, static_cols, static, sales, random_state)
    x_test, _, previous_month = build_ratio_model_frame(
        static, sales, dates, [target_date], missing_target=True
    )
    model_pred = previous_month.to_numpy() * np.exp(ratio_model.predict(x_test))

    ratio_2023 = (sales[(2023, 3)] / sales[(2023, 2)]).median()
    ratio_2024_day_adjusted = (sales[(2024, 3)] / sales[(2024, 2)]).median() * (29 / 28)
    calendar_ratio = 0.70 * ratio_2023 + 0.30 * ratio_2024_day_adjusted
    calendar_pred = previous_month.to_numpy() * calendar_ratio

    jan_growth = sales[(2025, 1)] / sales[(2024, 1)]
    feb_growth_day_adjusted = (sales[(2025, 2)] / sales[(2024, 2)]) * (29 / 28)
    growth_raw = (jan_growth + feb_growth_day_adjusted) / 2
    growth = growth_raw.clip(growth_raw.quantile(0.05), growth_raw.quantile(0.95))
    growth_pred = (sales[(2024, 3)] * growth).to_numpy()

    return 0.55 * calendar_pred + 0.25 * model_pred + 0.20 * growth_pred


def make_march_features(year, static, sales, dynamic, dynamic_cols):
    features = static.copy()
    month_refs = [
        (year, 2, "feb"),
        (year, 1, "jan"),
        (year - 1, 3, "prev_mar"),
        (year - 1, 2, "prev_feb"),
        (year - 1, 1, "prev_jan"),
        (year - 2, 3, "prev2_mar"),
    ]

    for ref_year, ref_month, name in month_refs:
        if (ref_year, ref_month) in sales.columns:
            features[f"log_{name}"] = np.log1p(sales[(ref_year, ref_month)])
            features[name] = sales[(ref_year, ref_month)]
        else:
            features[f"log_{name}"] = np.nan
            features[name] = np.nan

    features["feb_jan"] = sales[(year, 2)] / sales[(year, 1)]
    if (year - 1, 2) in sales.columns:
        features["jan_yoy"] = sales[(year, 1)] / sales[(year - 1, 1)]
        features["feb_yoy"] = sales[(year, 2)] / sales[(year - 1, 2)]
        features["prev_mar_feb"] = sales[(year - 1, 3)] / sales[(year - 1, 2)]
        features["prev_mar_scaled_feb"] = sales[(year, 2)] * (
            sales[(year - 1, 3)] / sales[(year - 1, 2)]
        )
        features["prev_mar_scaled_yoy"] = sales[(year - 1, 3)] * (
            (sales[(year, 1)] / sales[(year - 1, 1)] + sales[(year, 2)] / sales[(year - 1, 2)]) / 2
        )

    for col in dynamic_cols:
        table = dynamic[col]
        for ref_year, ref_month, name in [
            (year, 2, "feb"),
            (year, 1, "jan"),
            (year - 1, 3, "prev_mar"),
            (year - 1, 2, "prev_feb"),
        ]:
            if (ref_year, ref_month) in table.columns:
                features[f"{col}_{name}"] = table[(ref_year, ref_month)]
            else:
                features[f"{col}_{name}"] = np.nan

        if (year - 1, 3) in table.columns and (year - 1, 2) in table.columns:
            features[f"{col}_prev_mar_feb"] = table[(year - 1, 3)] / table[(year - 1, 2)].replace(0, np.nan)

    features["year"] = year
    return features.reset_index(drop=True)


def make_momentum_features(year, static, sales, dynamic, dynamic_cols):
    features = make_march_features(year, static, sales, dynamic, dynamic_cols)

    jan = sales[(year, 1)]
    feb = sales[(year, 2)]
    prev_jan = sales[(year - 1, 1)] if (year - 1, 1) in sales.columns else pd.Series(np.nan, index=static.index)
    prev_feb = sales[(year - 1, 2)] if (year - 1, 2) in sales.columns else pd.Series(np.nan, index=static.index)

    jan_yoy = finite_ratio(jan, prev_jan)
    feb_yoy = finite_ratio(feb, prev_feb)
    features["yoy_momentum"] = finite_ratio(feb_yoy, jan_yoy)
    features["yoy_momentum_diff"] = feb_yoy - jan_yoy
    features["mom_ratio_yoy"] = finite_ratio(finite_ratio(feb, jan), finite_ratio(prev_feb, prev_jan))
    features["feb_to_jan_feb_sum"] = feb / (jan + feb).replace(0, np.nan)

    recent_dates = [(year, 2), (year, 1), (year - 1, 12), (year - 1, 11), (year - 1, 10), (year - 1, 9)]
    vals = [np.log1p(sales[d]) for d in recent_dates if d in sales.columns]
    if len(vals) >= 4:
        recent = pd.concat(vals, axis=1)
        features["recent_log_mean"] = recent.mean(axis=1).to_numpy()
        features["recent_log_std"] = recent.std(axis=1).to_numpy()

    return features


def fit_hgb_momentum_model(train, static_cols, static, sales, dynamic, dynamic_cols, iterations=300):
    x_2023 = make_momentum_features(2023, static, sales, dynamic, dynamic_cols)
    x_2024 = make_momentum_features(2024, static, sales, dynamic, dynamic_cols)
    x_train = pd.concat([x_2023, x_2024], ignore_index=True)
    y_train = np.concatenate(
        [
            np.log((sales[(2023, 3)] / sales[(2023, 2)]).to_numpy()),
            np.log((sales[(2024, 3)] / sales[(2024, 2)]).to_numpy()),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_columns(static_cols, train),
            )
        ],
        remainder=SimpleImputer(strategy="median"),
    )
    model = make_pipeline(
        preprocessor,
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=iterations,
            learning_rate=0.03,
            max_leaf_nodes=12,
            l2_regularization=0.15,
            random_state=123,
        ),
    )
    model.fit(x_train, y_train)
    return model


def fit_catboost_momentum_model(train, static_cols, static, sales, dynamic, dynamic_cols, iterations=400):
    x_train = pd.concat(
        [
            make_momentum_features(2023, static, sales, dynamic, dynamic_cols),
            make_momentum_features(2024, static, sales, dynamic, dynamic_cols),
        ],
        ignore_index=True,
    )
    y_train = np.concatenate(
        [
            np.log((sales[(2023, 3)] / sales[(2023, 2)].replace(0, np.nan)).to_numpy()),
            np.log((sales[(2024, 3)] / sales[(2024, 2)].replace(0, np.nan)).to_numpy()),
        ]
    )

    cat_cols = [col for col in categorical_columns(static_cols, train) if col in x_train.columns]
    for col in cat_cols:
        x_train[col] = x_train[col].astype("string").fillna("missing")

    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.035,
        depth=5,
        l2_leaf_reg=6.0,
        loss_function="MAE",
        random_seed=123,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train, cat_features=cat_cols)
    return model, cat_cols


def predict_march_from_ratio_model(model, year, static, sales, dynamic, dynamic_cols, cat_cols=None):
    x_target = make_momentum_features(year, static, sales, dynamic, dynamic_cols)
    if cat_cols is not None:
        for col in cat_cols:
            x_target[col] = x_target[col].astype("string").fillna("missing")
    feb = sales[(year, 2)].to_numpy()
    return feb * np.exp(model.predict(x_target))


def geometric_preserve_blend(reference_pred, model_pred, weight):
    blended = (1 - weight) * reference_pred + weight * model_pred
    reference_geo_mean = np.exp(np.mean(np.log(np.maximum(reference_pred, 1e-9))))
    blended_geo_mean = np.exp(np.mean(np.log(np.maximum(blended, 1e-9))))
    return blended * (reference_geo_mean / blended_geo_mean)


def geometric_align(pred, reference_pred):
    pred_geo_mean = np.exp(np.mean(np.log(np.maximum(pred, 1e-9))))
    reference_geo_mean = np.exp(np.mean(np.log(np.maximum(reference_pred, 1e-9))))
    return pred * (reference_geo_mean / pred_geo_mean)


def align_feature_frames(x_train, x_target):
    columns = list(dict.fromkeys(list(x_train.columns) + list(x_target.columns)))
    return x_train.reindex(columns=columns), x_target.reindex(columns=columns)


def original_blend_prediction_for_year(train, static_cols, static, sales_full, target_year, random_state):
    target_date = (target_year, 3)
    prev_date = (target_year, 2)
    sales = sales_full.loc[:, sales_full.columns <= prev_date]
    dates = list(sales.columns)

    ratio_model = fit_generic_ratio_model(train, static_cols, static, sales, random_state)
    x_test, _, previous_month = build_ratio_model_frame(
        static, sales, dates, [target_date], missing_target=True
    )
    model_pred = previous_month.to_numpy() * np.exp(ratio_model.predict(x_test))

    ratios = []
    weights = []
    for hist_year, weight in [(target_year - 2, 0.70), (target_year - 1, 0.30)]:
        hist_target = (hist_year, 3)
        hist_prev = (hist_year, 2)
        if hist_target in sales_full.columns and hist_prev in sales_full.columns:
            ratio = (sales_full[hist_target] / sales_full[hist_prev]).median()
            day_adjustment = calendar.monthrange(hist_year, 2)[1] / calendar.monthrange(target_year, 2)[1]
            ratios.append(ratio * day_adjustment)
            weights.append(weight)

    if ratios:
        weights = np.array(weights, dtype=float)
        calendar_ratio = float(np.dot(weights / weights.sum(), np.array(ratios)))
    else:
        calendar_ratio = 1.0
    calendar_pred = previous_month.to_numpy() * calendar_ratio

    if (target_year - 1, 3) in sales_full.columns:
        jan_growth = sales_full[(target_year, 1)] / sales_full[(target_year - 1, 1)]
        feb_growth = (sales_full[(target_year, 2)] / sales_full[(target_year - 1, 2)]) * (
            calendar.monthrange(target_year - 1, 2)[1] / calendar.monthrange(target_year, 2)[1]
        )
        growth_raw = (jan_growth + feb_growth) / 2
        growth = growth_raw.clip(growth_raw.quantile(0.05), growth_raw.quantile(0.95))
        growth_pred = (sales_full[(target_year - 1, 3)] * growth).to_numpy()
    else:
        growth_pred = calendar_pred

    return 0.55 * calendar_pred + 0.25 * model_pred + 0.20 * growth_pred


def fit_hgb_momentum_model_years(train, static_cols, static, sales, dynamic, dynamic_cols, train_years):
    frames = [make_momentum_features(year, static, sales, dynamic, dynamic_cols) for year in train_years]
    targets = [
        np.log((sales[(year, 3)] / sales[(year, 2)].replace(0, np.nan)).to_numpy())
        for year in train_years
    ]
    x_train = pd.concat(frames, ignore_index=True)
    y_train = np.concatenate(targets)

    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_columns(static_cols, train),
            )
        ],
        remainder=SimpleImputer(strategy="median"),
    )
    model = make_pipeline(
        preprocessor,
        HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=300,
            learning_rate=0.03,
            max_leaf_nodes=12,
            l2_regularization=0.15,
            random_state=123,
        ),
    )
    model.fit(x_train, y_train)
    return model


def fit_catboost_momentum_model_years(train, static_cols, static, sales, dynamic, dynamic_cols, train_years, iterations):
    frames = [make_momentum_features(year, static, sales, dynamic, dynamic_cols) for year in train_years]
    targets = [
        np.log((sales[(year, 3)] / sales[(year, 2)].replace(0, np.nan)).to_numpy())
        for year in train_years
    ]
    x_train = pd.concat(frames, ignore_index=True)
    y_train = np.concatenate(targets)

    cat_cols = [col for col in categorical_columns(static_cols, train) if col in x_train.columns]
    for col in cat_cols:
        x_train[col] = x_train[col].astype("string").fillna("missing")

    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.035,
        depth=5,
        l2_leaf_reg=6.0,
        loss_function="MAE",
        random_seed=123,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train, cat_features=cat_cols)
    return model, cat_cols


def simulate_old_style_prediction_2024(
    train, static_cols, static, sales, dynamic, dynamic_cols, random_state, catboost_iterations=300
):
    original_pred = original_blend_prediction_for_year(
        train, static_cols, static, sales, 2024, random_state
    )

    x_target = make_momentum_features(2024, static, sales, dynamic, dynamic_cols)

    hgb_train = make_momentum_features(2023, static, sales, dynamic, dynamic_cols)
    hgb_train, hgb_target = align_feature_frames(hgb_train, x_target)
    hgb_model = fit_hgb_momentum_model_years(
        train, static_cols, static, sales, dynamic, dynamic_cols, [2023]
    )
    hgb_pred = sales[(2024, 2)].to_numpy() * np.exp(hgb_model.predict(hgb_target))

    cat_train = make_momentum_features(2023, static, sales, dynamic, dynamic_cols)
    cat_train, cat_target = align_feature_frames(cat_train, x_target)
    cat_cols = [col for col in categorical_columns(static_cols, train) if col in cat_train.columns]
    for col in cat_cols:
        cat_train[col] = cat_train[col].astype("string").fillna("missing")
        cat_target[col] = cat_target[col].astype("string").fillna("missing")
    cat_model = CatBoostRegressor(
        iterations=catboost_iterations,
        learning_rate=0.035,
        depth=5,
        l2_leaf_reg=6.0,
        loss_function="MAE",
        random_seed=123,
        verbose=False,
        allow_writing_files=False,
    )
    y_train = np.log((sales[(2023, 3)] / sales[(2023, 2)].replace(0, np.nan)).to_numpy())
    cat_model.fit(cat_train, y_train, cat_features=cat_cols)
    cat_pred = sales[(2024, 2)].to_numpy() * np.exp(cat_model.predict(cat_target))

    return geometric_preserve_blend(original_pred, 0.70 * cat_pred + 0.30 * hgb_pred, 0.45)


def add_residual_features(features, year, static, static_cols, sales, dynamic, dynamic_cols):
    population = static[static_cols[4]].astype(float)
    households = static[static_cols[5]].astype(float)
    foot = static[static_cols[6]].astype(float)
    auto = static[static_cols[7]].astype(float)
    registers = static[static_cols[14]].astype(float)
    groceries = static[static_cols[12]].astype(float)
    pyaterochka = static[static_cols[13]].astype(float)
    traffic = foot + auto

    features["household_size_proxy"] = population / households.replace(0, np.nan)
    features["traffic_total"] = traffic
    features["auto_share"] = auto / traffic.replace(0, np.nan)
    features["traffic_per_register"] = traffic / registers.replace(0, np.nan)
    features["food_competition_sum"] = groceries + pyaterochka
    features["pyat_share_food"] = pyaterochka / (groceries + pyaterochka + 1)
    features["grocery_per_traffic"] = groceries / (traffic + 1)
    features["pyat_per_traffic"] = pyaterochka / (traffic + 1)
    features["population_per_register"] = population / registers.replace(0, np.nan)

    for name, col in zip(["promo", "items", "cancels", "hours"], dynamic_cols):
        table = dynamic[col]
        feb = table[(year, 2)].astype(float)
        jan = table[(year, 1)].astype(float)
        prev_feb = table[(year - 1, 2)].astype(float)
        prev_jan = table[(year - 1, 1)].astype(float)
        features[f"{name}_feb_jan_diff"] = feb - jan
        features[f"{name}_feb_jan_ratio"] = finite_ratio(feb, jan)
        features[f"{name}_feb_yoy"] = finite_ratio(feb, prev_feb)
        features[f"{name}_yoy_momentum"] = finite_ratio(
            finite_ratio(feb, prev_feb), finite_ratio(jan, prev_jan)
        )

    promo = dynamic[dynamic_cols[0]][(year, 2)].astype(float)
    items = dynamic[dynamic_cols[1]][(year, 2)].astype(float)
    cancels = dynamic[dynamic_cols[2]][(year, 2)].astype(float)
    hours = dynamic[dynamic_cols[3]][(year, 2)].astype(float)
    features["promo_share_feb"] = promo / items.replace(0, np.nan)
    features["cancels_per_hour_feb"] = cancels / hours.replace(0, np.nan)
    features["sales_per_item_feb"] = sales[(year, 2)] / items.replace(0, np.nan)
    features["sales_per_cancel_feb"] = sales[(year, 2)] / cancels.replace(0, np.nan)

    recent = []
    for date in [(year, 2), (year, 1), (year - 1, 12), (year - 1, 11), (year - 1, 10), (year - 1, 9)]:
        if date in sales.columns:
            recent.append(np.log1p(sales[date]))
    if len(recent) >= 4:
        matrix = pd.concat(recent, axis=1)
        features["recent_log_range"] = (matrix.max(axis=1) - matrix.min(axis=1)).to_numpy()
        features["recent_log_iqr"] = (
            matrix.quantile(0.75, axis=1) - matrix.quantile(0.25, axis=1)
        ).to_numpy()
        x = np.arange(matrix.shape[1], dtype=float)
        centered = x - x.mean()
        features["recent_log_slope"] = (
            (matrix - matrix.mean(axis=1).to_numpy()[:, None]) @ centered / np.sum(centered**2)
        ).to_numpy()

    for label, group_col in [
        ("open", static_cols[0]),
        ("area", static_cols[1]),
        ("city", static_cols[2]),
        ("region", static_cols[3]),
    ]:
        group = static[group_col]
        features[f"{label}_count"] = group.map(group.value_counts()).to_numpy()
        priors = []
        for hist_year in [year - 2, year - 1]:
            if (hist_year, 3) not in sales.columns or (hist_year, 2) not in sales.columns:
                continue
            ratio = sales[(hist_year, 3)] / sales[(hist_year, 2)]
            frame = pd.DataFrame({"group": group.to_numpy(), "ratio": ratio.to_numpy()}, index=static.index)
            median = frame.groupby("group")["ratio"].transform("median")
            count = frame.groupby("group")["ratio"].transform("count")
            shrink = count / (count + 50)
            priors.append(shrink * median + (1 - shrink) * ratio.median())
        if priors:
            features[f"{label}_mar_ratio_prior"] = pd.concat(priors, axis=1).mean(axis=1).to_numpy()

    return features.replace([np.inf, -np.inf], np.nan)


def make_residual_features(year, static, static_cols, sales, dynamic, dynamic_cols):
    features = make_momentum_features(year, static, sales, dynamic, dynamic_cols)
    return add_residual_features(features, year, static, static_cols, sales, dynamic, dynamic_cols)


def fit_residual_model(x_train, y_train, cat_cols, seed, iterations):
    x_train = x_train.copy()
    for col in cat_cols:
        x_train[col] = x_train[col].astype("string").fillna("missing")
    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.025,
        depth=4,
        l2_leaf_reg=20.0,
        loss_function="MAE",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train, cat_features=cat_cols)
    return model


def residual_feature_correction(
    old_pred, train, static_cols, static, sales, dynamic, dynamic_cols, alpha, random_state, config
):
    old_2024 = simulate_old_style_prediction_2024(
        train,
        static_cols,
        static,
        sales,
        dynamic,
        dynamic_cols,
        random_state,
        catboost_iterations=config.catboost_iterations,
    )
    actual_2024 = sales[(2024, 3)].to_numpy()
    y_train = np.log(actual_2024 / np.maximum(old_2024, 1.0))

    x_train = make_residual_features(2024, static, static_cols, sales, dynamic, dynamic_cols)
    x_target = make_residual_features(2025, static, static_cols, sales, dynamic, dynamic_cols)
    x_train, x_target = align_feature_frames(x_train, x_target)
    cat_cols = [col for col in categorical_columns(static_cols, train) if col in x_train.columns]

    predictions = []
    for seed in config.residual_seeds:
        model = fit_residual_model(x_train, y_train, cat_cols, seed, config.residual_iterations)
        target_frame = x_target.copy()
        for col in cat_cols:
            target_frame[col] = target_frame[col].astype("string").fillna("missing")
        predictions.append(model.predict(target_frame))

    residual_pred = np.mean(predictions, axis=0)
    residual_pred = np.clip(residual_pred, np.quantile(y_train, 0.02), np.quantile(y_train, 0.98))
    corrected = old_pred * np.exp(alpha * residual_pred)
    return geometric_align(corrected, old_pred)


def add_transition_group_features(features, target_date, static, static_cols, sales):
    target_year, target_month = target_date
    target_prev = previous_month(target_date, 1)
    historical_ratios = []

    for offset in [1, 2]:
        hist_target = (target_year - offset, target_month)
        hist_prev = previous_month(hist_target, 1)
        if hist_target not in sales.columns or hist_prev not in sales.columns:
            continue
        day_adjustment = (
            calendar.monthrange(hist_prev[0], hist_prev[1])[1]
            / calendar.monthrange(target_prev[0], target_prev[1])[1]
        ) * (
            calendar.monthrange(target_year, target_month)[1]
            / calendar.monthrange(hist_target[0], hist_target[1])[1]
        )
        ratio = finite_ratio(sales[hist_target], sales[hist_prev]) * day_adjustment
        historical_ratios.append((offset, ratio))

    group_sources = [
        ("open", static[static_cols[0]]),
        ("area", static[static_cols[1]]),
        ("city", static[static_cols[2]]),
        ("region", static[static_cols[3]]),
        ("region_area", static[static_cols[3]].astype(str) + "|" + static[static_cols[1]].astype(str)),
    ]

    for label, group in group_sources:
        features[f"transition_{label}_count"] = group.map(group.value_counts()).to_numpy()
        priors = []
        for offset, ratio in historical_ratios:
            frame = pd.DataFrame({"group": group.to_numpy(), "ratio": ratio.to_numpy()}, index=static.index)
            grouped = frame.groupby("group")["ratio"]
            median = grouped.transform("median")
            count = grouped.transform("count")
            shrink = count / (count + 30)
            prior = shrink * median + (1 - shrink) * ratio.median()
            features[f"transition_{label}_ratio_prior_y{offset}"] = prior.to_numpy()
            priors.append(prior)
        if priors:
            features[f"transition_{label}_ratio_prior_mean"] = pd.concat(priors, axis=1).mean(axis=1).to_numpy()

    features["transition_region_area_combo"] = (
        static[static_cols[3]].astype(str) + "|" + static[static_cols[1]].astype(str)
    ).to_numpy()
    return features


def make_transition_features(
    target_date, static, static_cols, sales, dynamic, dynamic_cols, use_group_priors=False
):
    target_year, target_month = target_date
    prev_date = previous_month(target_date, 1)

    features = static.copy()
    features["target_year"] = target_year
    features["target_month"] = target_month
    features["target_t"] = (target_year - 2023) * 12 + target_month
    features["target_days"] = calendar.monthrange(target_year, target_month)[1]
    features["prev_days"] = calendar.monthrange(prev_date[0], prev_date[1])[1]
    features["day_ratio"] = features["target_days"] / features["prev_days"]
    features["month_sin"] = np.sin(2 * np.pi * target_month / 12)
    features["month_cos"] = np.cos(2 * np.pi * target_month / 12)

    for lag in [1, 2, 3, 4, 5, 6, 11, 12, 13, 14]:
        lag_date = previous_month(target_date, lag)
        if lag_date in sales.columns:
            value = sales[lag_date]
            features[f"transition_lag{lag}"] = value
            features[f"transition_loglag{lag}"] = np.log1p(value)
        else:
            features[f"transition_lag{lag}"] = np.nan
            features[f"transition_loglag{lag}"] = np.nan

    for left, right in [(1, 2), (1, 3), (1, 6), (1, 12), (2, 13), (12, 13), (13, 14)]:
        left_date = previous_month(target_date, left)
        right_date = previous_month(target_date, right)
        if left_date in sales.columns and right_date in sales.columns:
            features[f"transition_rat{left}_{right}"] = finite_ratio(sales[left_date], sales[right_date])
        else:
            features[f"transition_rat{left}_{right}"] = np.nan

    recent = [
        np.log1p(sales[previous_month(target_date, lag)])
        for lag in [1, 2, 3, 4, 5, 6]
        if previous_month(target_date, lag) in sales.columns
    ]
    if recent:
        matrix = pd.concat(recent, axis=1)
        features["transition_recent_log_mean"] = matrix.mean(axis=1).to_numpy()
        features["transition_recent_log_std"] = matrix.std(axis=1).to_numpy()
        features["transition_recent_log_range"] = (matrix.max(axis=1) - matrix.min(axis=1)).to_numpy()
        x = np.arange(matrix.shape[1], dtype=float)
        centered = x - x.mean()
        denom = np.sum(centered**2)
        if denom > 0:
            features["transition_recent_log_slope"] = (
                (matrix - matrix.mean(axis=1).to_numpy()[:, None]) @ centered / denom
            ).to_numpy()

    historical_ratios = []
    for offset in [1, 2]:
        hist_target = (target_year - offset, target_month)
        hist_prev = previous_month(hist_target, 1)
        col_prefix = f"transition_hist_ratio_y{offset}"
        if hist_target in sales.columns and hist_prev in sales.columns:
            ratio = finite_ratio(sales[hist_target], sales[hist_prev])
            day_adjustment = (
                calendar.monthrange(hist_prev[0], hist_prev[1])[1]
                / calendar.monthrange(prev_date[0], prev_date[1])[1]
            ) * (
                calendar.monthrange(target_year, target_month)[1]
                / calendar.monthrange(hist_target[0], hist_target[1])[1]
            )
            adjusted = ratio * day_adjustment
            historical_ratios.append(adjusted)
            features[col_prefix] = adjusted.to_numpy()
        else:
            features[col_prefix] = np.nan

    if historical_ratios:
        ratio_matrix = pd.concat(historical_ratios, axis=1)
        features["transition_hist_ratio_mean"] = ratio_matrix.mean(axis=1).to_numpy()
        features["transition_hist_ratio_median"] = ratio_matrix.median(axis=1).to_numpy()
    else:
        features["transition_hist_ratio_mean"] = np.nan
        features["transition_hist_ratio_median"] = np.nan

    for raw_col, name in zip(dynamic_cols, ["promo", "items", "cancels", "hours"]):
        table = dynamic[raw_col]
        for lag in [1, 2, 3, 12, 13]:
            lag_date = previous_month(target_date, lag)
            features[f"transition_{name}_lag{lag}"] = (
                table[lag_date] if lag_date in table.columns else np.nan
            )
        for left, right in [(1, 2), (1, 12), (2, 13)]:
            left_date = previous_month(target_date, left)
            right_date = previous_month(target_date, right)
            if left_date in table.columns and right_date in table.columns:
                features[f"transition_{name}_rat{left}_{right}"] = finite_ratio(
                    table[left_date].astype(float), table[right_date].astype(float)
                )
            else:
                features[f"transition_{name}_rat{left}_{right}"] = np.nan

    population = static[static_cols[4]].astype(float)
    households = static[static_cols[5]].astype(float)
    foot = static[static_cols[6]].astype(float)
    auto = static[static_cols[7]].astype(float)
    groceries = static[static_cols[12]].astype(float)
    pyaterochka = static[static_cols[13]].astype(float)
    registers = static[static_cols[14]].astype(float)
    traffic = foot + auto

    features["transition_household_size_proxy"] = population / households.replace(0, np.nan)
    features["transition_traffic_total"] = traffic
    features["transition_traffic_per_register"] = traffic / registers.replace(0, np.nan)
    features["transition_food_competition_sum"] = groceries + pyaterochka
    features["transition_pyat_share_food"] = pyaterochka / (groceries + pyaterochka + 1)
    features["transition_sales_per_register_lag1"] = sales[prev_date] / registers.replace(0, np.nan)
    features["transition_sales_per_traffic_lag1"] = sales[prev_date] / (traffic + 1)
    if use_group_priors:
        features = add_transition_group_features(features, target_date, static, static_cols, sales)

    return features.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def build_transition_model_frame(
    target_dates, static, static_cols, sales, dynamic, dynamic_cols, use_group_priors=False
):
    rows = []
    targets = []
    for target_date in target_dates:
        prev_date = previous_month(target_date, 1)
        if target_date not in sales.columns or prev_date not in sales.columns:
            continue
        rows.append(
            make_transition_features(
                target_date,
                static,
                static_cols,
                sales,
                dynamic,
                dynamic_cols,
                use_group_priors=use_group_priors,
            )
        )
        targets.append(np.log(finite_ratio(sales[target_date], sales[prev_date]).to_numpy()))

    x_train = pd.concat(rows, ignore_index=True)
    y_train = np.concatenate(targets)
    return x_train, y_train


def fit_transition_model(x_train, y_train, cat_cols, seed, iterations):
    x_train = x_train.copy()
    for col in cat_cols:
        x_train[col] = x_train[col].astype("string").fillna("missing")
    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.035,
        depth=5,
        l2_leaf_reg=12.0,
        loss_function="MAE",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x_train, y_train, cat_features=cat_cols)
    return model


def transition_shape_prediction(
    reference_pred, train, static_cols, static, sales, dynamic, dynamic_cols, config
):
    target_date = (config.target_year, config.target_month)
    train_dates = list(sales.columns)[1:]
    x_train, y_train = build_transition_model_frame(
        train_dates,
        static,
        static_cols,
        sales,
        dynamic,
        dynamic_cols,
        use_group_priors=config.transition_use_group_priors,
    )
    x_target = make_transition_features(
        target_date,
        static,
        static_cols,
        sales,
        dynamic,
        dynamic_cols,
        use_group_priors=config.transition_use_group_priors,
    )
    x_train, x_target = align_feature_frames(x_train, x_target)

    cat_cols = [col for col in categorical_columns(static_cols, train) if col in x_train.columns]
    extra_cat_cols = [
        col
        for col in x_train.columns
        if str(x_train[col].dtype) in {"object", "string"} and col not in cat_cols
    ]
    cat_cols = cat_cols + extra_cat_cols
    target_frame = x_target.copy()
    for col in cat_cols:
        target_frame[col] = target_frame[col].astype("string").fillna("missing")

    predictions = []
    for seed in config.transition_seeds:
        model = fit_transition_model(
            x_train, y_train, cat_cols, seed=seed, iterations=config.transition_iterations
        )
        predictions.append(model.predict(target_frame))

    log_ratio_pred = np.mean(predictions, axis=0)
    prev_date = previous_month(target_date, 1)
    transition_pred = sales[prev_date].to_numpy() * np.exp(log_ratio_pred)
    return geometric_align(np.maximum(transition_pred, 1.0), reference_pred)


def build_submission(config=Config()):
    print("Loading training data...", flush=True)
    train, year_col, month_col, target_col = load_training_data(config.train_path)
    train = apply_store_sample(train, config.sample_stores)
    if config.sample_stores is not None:
        print(f"Using sample of {train['new_id'].nunique()} stores.", flush=True)
    static, static_cols, dynamic, dynamic_cols, sales = make_wide_tables(
        train, year_col, month_col, target_col
    )

    target_date = (config.target_year, config.target_month)
    print("Building calendar and ratio baseline...", flush=True)
    original_pred = original_blend_prediction(
        train, static_cols, static, sales, target_date, config.random_state
    )

    print("Training HGB momentum model...", flush=True)
    hgb_model = fit_hgb_momentum_model(
        train, static_cols, static, sales, dynamic, dynamic_cols, iterations=config.hgb_iterations
    )
    hgb_pred = predict_march_from_ratio_model(
        hgb_model, config.target_year, static, sales, dynamic, dynamic_cols
    )

    print("Training CatBoost momentum model...", flush=True)
    cat_model, cat_cols = fit_catboost_momentum_model(
        train, static_cols, static, sales, dynamic, dynamic_cols, iterations=config.catboost_iterations
    )
    cat_pred = predict_march_from_ratio_model(
        cat_model, config.target_year, static, sales, dynamic, dynamic_cols, cat_cols=cat_cols
    )

    model_pred = config.catboost_share * cat_pred + (1 - config.catboost_share) * hgb_pred
    old_pred = np.maximum(geometric_preserve_blend(original_pred, model_pred, config.blend_weight), 1.0)
    print("Training residual correction models...", flush=True)
    pred = residual_feature_correction(
        old_pred,
        train,
        static_cols,
        static,
        sales,
        dynamic,
        dynamic_cols,
        config.residual_alpha,
        config.random_state,
        config,
    )

    if config.transition_blend_weight > 0:
        print("Training transition-shape model...", flush=True)
        transition_pred = transition_shape_prediction(
            pred, train, static_cols, static, sales, dynamic, dynamic_cols, config
        )
        pred = geometric_preserve_blend(pred, transition_pred, config.transition_blend_weight)

    pred = np.maximum(pred, 1.0)

    submission = pd.DataFrame({"new_id": sales.index.to_numpy(), "rto": pred})
    submission.to_csv(config.output_path, index=False)
    if config.test_copy_path:
        shutil.copyfile(config.output_path, config.test_copy_path)
    return submission


def parse_args():
    parser = argparse.ArgumentParser(description="Build the final retail RTO forecast submission.")
    parser.add_argument("--train-path", default=Config.train_path)
    parser.add_argument("--output-path", default=Config.output_path)
    parser.add_argument("--test-copy-path", default=Config.test_copy_path)
    parser.add_argument("--no-test-copy", action="store_true")
    parser.add_argument("--sample-stores", type=int, default=None)
    parser.add_argument("--fast", action="store_true", help="Use a small, quick model configuration for smoke tests.")
    parser.add_argument("--no-transition", action="store_true")
    parser.add_argument("--transition-iterations", type=int, default=Config.transition_iterations)
    parser.add_argument(
        "--transition-seeds",
        default=",".join(str(seed) for seed in Config.transition_seeds),
        help="Comma-separated CatBoost seeds for the transition-shape model.",
    )
    return parser.parse_args()


def config_from_args(args):
    transition_seeds = tuple(
        int(seed.strip()) for seed in args.transition_seeds.split(",") if seed.strip()
    )
    config = replace(
        Config(),
        train_path=args.train_path,
        output_path=args.output_path,
        test_copy_path=None if args.no_test_copy else args.test_copy_path,
        sample_stores=args.sample_stores,
        transition_blend_weight=0.0 if args.no_transition else Config.transition_blend_weight,
        transition_iterations=args.transition_iterations,
        transition_seeds=transition_seeds,
    )
    if args.fast:
        config = replace(
            config,
            sample_stores=args.sample_stores or 50,
            hgb_iterations=20,
            catboost_iterations=20,
            residual_iterations=20,
            residual_seeds=(3001,),
            transition_blend_weight=0.0,
        )
    return config


def main():
    config = config_from_args(parse_args())
    submission = build_submission(config)
    print(f"Wrote {config.output_path}")
    if config.test_copy_path:
        print(f"Copied to {config.test_copy_path}")
    print(f"Rows: {len(submission)}")
    print(submission["rto"].describe().to_string())


if __name__ == "__main__":
    main()
