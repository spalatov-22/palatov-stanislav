import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
import catboost as cb
from itertools import product
import warnings
import optuna
import os

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

CONFIG = {
    "use_optuna": True,
    "n_optuna_trials": 5,
    "n_folds": 7,
    "use_tta": True,
    "n_tta": 10,
    "use_ordered_boosting": True,
}


### Enhanced Feature Engineer
class EnhancedFeatureEngineer:
    def __init__(self):
        self.label_encoders = {}
        self.target_encoders = {}
        self.global_mean = None
        self.zip_stats = {}
        self.channel_stats = {}
        self.history_max = None
        self.recency_percentiles = None
        self.history_percentiles = None

    def target_encode(self, df, col, target_col="visit", smoothing=10, is_train=True):
        if is_train:
            self.global_mean = df[target_col].mean()
            agg = df.groupby(col)[target_col].agg(["mean", "count"])
            smoothed = (agg["count"] * agg["mean"] + smoothing * self.global_mean) / (
                agg["count"] + smoothing
            )
            self.target_encoders[col] = smoothed.to_dict()
        return df[col].map(self.target_encoders[col]).fillna(self.global_mean)

    def fit_transform(self, df, is_train=True):
        df = df.copy()

        df["recency_log"] = np.log1p(df["recency"])
        df["recency_squared"] = df["recency"] ** 2
        df["recency_cubed"] = df["recency"] ** 3
        df["recency_sqrt"] = np.sqrt(df["recency"])
        df["recency_inv"] = 1 / (df["recency"] + 1)

        df["history_log"] = np.log1p(df["history"])
        df["history_sqrt"] = np.sqrt(df["history"])
        df["history_squared"] = df["history"] ** 2
        df["history_cubed"] = df["history"] ** 3

        df["recency_score"] = 1 / (1 + df["recency"])
        if is_train:
            self.history_max = df["history"].max()
        df["monetary_score"] = df["history"] / self.history_max
        df["rfm_score"] = 0.5 * df["recency_score"] + 0.5 * df["monetary_score"]

        df["clv_proxy"] = df["history"] / (df["recency"] + 1)
        df["clv_proxy_log"] = np.log1p(df["clv_proxy"])
        df["history_per_month"] = df["history"] / (df["recency"] + 1)

        df["recency_history"] = df["recency"] * df["history"]
        df["recency_history_log"] = df["recency_log"] * df["history_log"]
        df["recency_div_history"] = df["recency"] / (df["history"] + 1)

        df["recency_bin"] = pd.cut(
            df["recency"], bins=[0, 3, 6, 9, 12, 100], labels=False
        )
        df["recency_very_recent"] = (df["recency"] <= 2).astype(int)
        df["recency_recent"] = ((df["recency"] > 2) & (df["recency"] <= 6)).astype(int)
        df["recency_mid"] = ((df["recency"] > 6) & (df["recency"] <= 10)).astype(int)
        df["recency_dormant"] = (df["recency"] > 10).astype(int)
        df["recency_very_dormant"] = (df["recency"] > 12).astype(int)

        df["history_bin"] = pd.cut(
            df["history"], bins=[0, 100, 200, 350, 500, 750, 1000, 10000], labels=False
        )
        df["history_very_low"] = (df["history"] < 100).astype(int)
        df["history_low"] = ((df["history"] >= 100) & (df["history"] < 200)).astype(int)
        df["history_medium"] = ((df["history"] >= 200) & (df["history"] < 500)).astype(
            int
        )
        df["history_high"] = (df["history"] >= 500).astype(int)
        df["history_very_high"] = (df["history"] >= 1000).astype(int)

        df["gender_both"] = df["mens"] * df["womens"]
        df["gender_either"] = ((df["mens"] + df["womens"]) > 0).astype(int)
        df["mens_only"] = ((df["mens"] == 1) & (df["womens"] == 0)).astype(int)
        df["womens_only"] = ((df["womens"] == 1) & (df["mens"] == 0)).astype(int)
        df["gender_none"] = ((df["mens"] == 0) & (df["womens"] == 0)).astype(int)
        df["gender_strength"] = df["mens"] + df["womens"]

        df["engaged"] = ((df["recency"] <= 6) & (df["history"] > 100)).astype(int)
        df["super_engaged"] = ((df["recency"] <= 3) & (df["history"] > 300)).astype(int)
        df["high_value"] = (df["history"] > 500).astype(int)
        df["very_high_value"] = (df["history"] >= 1000).astype(int)
        df["dormant"] = (df["recency"] > 10).astype(int)
        df["at_risk"] = ((df["recency"] > 8) & (df["history"] > 300)).astype(int)
        df["potential_high_value"] = (
            (df["recency"] <= 6) & (df["history"] >= 300) & (df["history"] < 500)
        ).astype(int)
        df["churning_high_value"] = (
            (df["recency"] > 8) & (df["history"] >= 500)
        ).astype(int)

        df["engagement_score"] = (
            df["recency_score"] * 0.4
            + df["monetary_score"] * 0.3
            + (1 - df["newbie"]) * 0.3
        )
        df["engagement_score_v2"] = df["recency_score"] * df["monetary_score"]
        df["engagement_score_v3"] = np.sqrt(df["recency_score"] * df["monetary_score"])

        df["newbie_engaged"] = df["newbie"] * df["engaged"]
        df["newbie_high_value"] = df["newbie"] * df["high_value"]
        df["newbie_mens"] = df["newbie"] * df["mens"]
        df["newbie_womens"] = df["newbie"] * df["womens"]
        df["newbie_recency"] = df["newbie"] * df["recency"]
        df["newbie_history"] = df["newbie"] * df["history_log"]
        df["newbie_rfm"] = df["newbie"] * df["rfm_score"]

        segment_map = {
            "1) $0 - $100": 1,
            "2) $100 - $200": 2,
            "3) $200 - $350": 3,
            "4) $350 - $500": 4,
            "5) $500 - $750": 5,
            "6) $750 - $1,000": 6,
            "7) $1,000 +": 7,
        }
        df["history_segment_order"] = df["history_segment"].map(segment_map).fillna(0)

        if is_train:
            df["zip_code_target_enc"] = self.target_encode(
                df, "zip_code", is_train=True
            )
            df["channel_target_enc"] = self.target_encode(df, "channel", is_train=True)
            df["history_segment_target_enc"] = self.target_encode(
                df, "history_segment", is_train=True
            )
        else:
            df["zip_code_target_enc"] = self.target_encode(
                df, "zip_code", is_train=False
            )
            df["channel_target_enc"] = self.target_encode(df, "channel", is_train=False)
            df["history_segment_target_enc"] = self.target_encode(
                df, "history_segment", is_train=False
            )

        if is_train:
            for col in ["recency", "history", "mens", "womens", "newbie"]:
                zip_agg = df.groupby("zip_code")[col].agg(["mean", "std", "median"])
                self.zip_stats[col] = zip_agg.to_dict()

        for col in ["recency", "history", "mens", "womens", "newbie"]:
            for stat in ["mean", "std", "median"]:
                df[f"zip_{col}_{stat}"] = (
                    df["zip_code"]
                    .map(self.zip_stats[col][stat])
                    .fillna(df[col].mean() if stat == "mean" else 0)
                )

        df["recency_vs_zip"] = df["recency"] - df["zip_recency_mean"]
        df["history_vs_zip"] = df["history"] - df["zip_history_mean"]

        if is_train:
            for col in ["recency", "history"]:
                ch_agg = df.groupby("channel")[col].agg(["mean", "std"])
                self.channel_stats[col] = ch_agg.to_dict()

        for col in ["recency", "history"]:
            for stat in ["mean", "std"]:
                df[f"channel_{col}_{stat}"] = (
                    df["channel"]
                    .map(self.channel_stats[col][stat])
                    .fillna(df[col].mean() if stat == "mean" else 0)
                )

        if is_train:
            self.recency_percentiles = np.percentile(
                df["recency"], [10, 25, 50, 75, 90]
            )
            self.history_percentiles = np.percentile(
                df["history"], [10, 25, 50, 75, 90]
            )

        df["recency_pct_rank"] = df["recency"].rank(pct=True)
        df["history_pct_rank"] = df["history"].rank(pct=True)
        df["recency_q1"] = (df["recency"] <= self.recency_percentiles[1]).astype(int)
        df["recency_q4"] = (df["recency"] >= self.recency_percentiles[3]).astype(int)
        df["history_q1"] = (df["history"] <= self.history_percentiles[1]).astype(int)
        df["history_q4"] = (df["history"] >= self.history_percentiles[3]).astype(int)

        cat_features = ["zip_code", "channel", "history_segment"]
        for col in cat_features:
            if is_train:
                self.label_encoders[col] = LabelEncoder()
                df[col + "_encoded"] = self.label_encoders[col].fit_transform(
                    df[col].astype(str)
                )
            else:
                df[col + "_encoded"] = self.label_encoders[col].transform(
                    df[col].astype(str)
                )

        df["mens_history"] = df["mens"] * df["history_log"]
        df["womens_history"] = df["womens"] * df["history_log"]
        df["mens_recency"] = df["mens"] * df["recency"]
        df["womens_recency"] = df["womens"] * df["recency"]
        df["mens_rfm"] = df["mens"] * df["rfm_score"]
        df["womens_rfm"] = df["womens"] * df["rfm_score"]
        df["mens_clv"] = df["mens"] * df["clv_proxy_log"]
        df["womens_clv"] = df["womens"] * df["clv_proxy_log"]

        df["channel_mens"] = df["channel_encoded"] * df["mens"]
        df["channel_womens"] = df["channel_encoded"] * df["womens"]
        df["channel_history"] = df["channel_encoded"] * df["history_log"]
        df["channel_recency"] = df["channel_encoded"] * df["recency_log"]
        df["channel_rfm"] = df["channel_encoded"] * df["rfm_score"]

        df["mens_attractiveness"] = (
            df["mens"]
            * df["history_high"]
            * df["recency_recent"]
            * (1 - df["womens_only"])
        )
        df["womens_attractiveness"] = (
            df["womens"]
            * df["history_high"]
            * df["recency_recent"]
            * (1 - df["mens_only"])
        )
        df["no_email_attractiveness"] = (
            (1 - df["engaged"]) * df["history_very_low"] * df["recency_dormant"]
        )
        df["mens_attractiveness_v2"] = (
            df["mens"] * df["rfm_score"] * (1 - df["womens_only"])
        )
        df["womens_attractiveness_v2"] = (
            df["womens"] * df["rfm_score"] * (1 - df["mens_only"])
        )

        df["rfm_engagement"] = df["rfm_score"] * df["engagement_score"]
        df["value_recency_ratio"] = df["history"] / (df["recency"] + 1)
        df["gender_value_score"] = df["gender_strength"] * df["history_log"]
        df["rfm_clv"] = df["rfm_score"] * df["clv_proxy_log"]
        df["engagement_clv"] = df["engagement_score"] * df["clv_proxy_log"]
        df["newbie_engagement_rfm"] = (
            df["newbie"] * df["engagement_score"] * df["rfm_score"]
        )

        df["history_recency_interaction"] = df["history_log"] * df["recency_inv"]
        df["gender_channel_interaction"] = df["gender_strength"] * df["channel_rfm"]
        df["rfm_engagement_interaction"] = df["rfm_score"] * df["engagement_score_v2"]

        df["rfm_score_squared"] = df["rfm_score"] ** 2
        df["engagement_score_squared"] = df["engagement_score"] ** 2
        df["clv_proxy_log_squared"] = df["clv_proxy_log"] ** 2

        df["rfm_engagement_squared"] = df["rfm_engagement"] ** 2
        df["mens_attractiveness_squared"] = df["mens_attractiveness"] ** 2
        df["womens_attractiveness_squared"] = df["womens_attractiveness"] ** 2

        df["rfm_clv_squared"] = (df["rfm_score"] * df["clv_proxy_log"]) ** 2
        df["engagement_clv_squared"] = (
            df["engagement_score"] * df["clv_proxy_log"]
        ) ** 2

        return df

    def get_feature_columns(self, df):
        exclude = ["id", "segment", "visit", "zip_code", "channel", "history_segment"]
        return [col for col in df.columns if col not in exclude]


### Optuna tuning for CatBoost
def catboost_optuna_tuning(X, y, n_trials=25):

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 400, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "depth": trial.suggest_int("depth", 5, 9),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
            "random_strength": trial.suggest_float("random_strength", 0, 10),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 10),
        }

        scores = []
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        for train_idx, val_idx in skf.split(X, y):
            model = cb.CatBoostClassifier(
                **params,
                random_seed=42,
                verbose=0,
                early_stopping_rounds=50,
                boosting_type=(
                    "Ordered" if CONFIG.get("use_ordered_boosting") else "Plain"
                ),
            )
            model.fit(
                X.iloc[train_idx],
                y.iloc[train_idx],
                eval_set=(X.iloc[val_idx], y.iloc[val_idx]),
            )
            pred = model.predict_proba(X.iloc[val_idx])[:, 1]
            score = roc_auc_score(y.iloc[val_idx], pred)
            scores.append(score)

        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    return study.best_params


### Enhanced CatBoost Model
class EnhancedCatBoostModel:
    def __init__(self, n_actions=3, config=None):
        self.n_actions = n_actions
        self.config = config or CONFIG
        self.action_names = ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]
        self.action_mapping = {name: idx for idx, name in enumerate(self.action_names)}
        self.models = {action: [] for action in range(n_actions)}
        self.calibrators = {action: None for action in range(n_actions)}
        self.best_params = {}

    def train(self, train_df, feature_cols):
        print("\n" + "=" * 80)
        print("TRAINING ENHANCED CATBOOST MODELS")
        print("=" * 80)

        for action_idx in range(self.n_actions):
            action_name = self.action_names[action_idx]
            print(f"\nAction {action_idx+1}/3: {action_name}")

            action_data = train_df[train_df["segment"] == action_name].copy()
            print(
                f"   Size: {len(action_data):,}, Visit rate: {action_data['visit'].mean():.4f}"
            )

            X = action_data[feature_cols]
            y = action_data["visit"]

            if self.config["use_optuna"]:
                print(f"   Optuna tuning ({self.config['n_optuna_trials']} trials)...")
                self.best_params[action_idx] = catboost_optuna_tuning(
                    X, y, n_trials=self.config["n_optuna_trials"]
                )
                print(f"   Best params found")
            else:
                self.best_params[action_idx] = {
                    "iterations": 600,
                    "learning_rate": 0.04,
                    "depth": 7,
                    "l2_leaf_reg": 3,
                }

            oof_predictions = np.zeros(len(X))
            skf = StratifiedKFold(
                n_splits=self.config["n_folds"], shuffle=True, random_state=RANDOM_SEED
            )

            for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model = cb.CatBoostClassifier(
                    **self.best_params[action_idx],
                    random_seed=RANDOM_SEED + fold_idx,
                    verbose=0,
                    early_stopping_rounds=50,
                    boosting_type=(
                        "Ordered"
                        if self.config.get("use_ordered_boosting")
                        else "Plain"
                    ),
                )
                model.fit(X_train, y_train, eval_set=(X_val, y_val))

                self.models[action_idx].append(model)
                oof_predictions[val_idx] = model.predict_proba(X_val)[:, 1]

                print(f"   Fold {fold_idx+1}/{self.config['n_folds']}")

            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(oof_predictions, y)
            self.calibrators[action_idx] = calibrator

        print("\nTraining complete!")

    def predict_rewards(self, df, feature_cols):
        X = df[feature_cols]
        n_samples = len(X)
        rewards = np.zeros((n_samples, self.n_actions))

        for action_idx in range(self.n_actions):
            fold_preds = []

            for model in self.models[action_idx]:
                pred = model.predict_proba(X)[:, 1]
                fold_preds.append(pred)

            mean_pred = np.mean(fold_preds, axis=0)
            mean_pred = np.clip(mean_pred, 0, 1)

            calibrated_pred = self.calibrators[action_idx].predict(mean_pred)
            rewards[:, action_idx] = np.clip(calibrated_pred, 0, 1)

        return rewards


### Enhanced Test-Time Augmentation
def predict_with_tta(model, df, feature_cols, n_tta=10, noise_level=0.01):
    predictions = []

    continuous_cols = [
        "recency",
        "history",
        "recency_log",
        "history_log",
        "recency_sqrt",
        "history_sqrt",
        "rfm_score",
        "clv_proxy",
        "engagement_score",
        "monetary_score",
        "recency_score",
    ]

    pred_original = model.predict_rewards(df, feature_cols)
    predictions.append(pred_original)

    noise_levels = [noise_level * (1 + 0.2 * i) for i in range(n_tta - 1)]

    for i, noise in enumerate(noise_levels):
        df_aug = df.copy()

        for col in continuous_cols:
            if col in df_aug.columns:
                noise_vals = np.random.normal(0, noise, len(df_aug))
                df_aug[col] = df_aug[col] * (1 + noise_vals)

        pred_aug = model.predict_rewards(df_aug, feature_cols)
        predictions.append(pred_aug)

    return np.mean(predictions, axis=0)


### Advanced Doubly Robust Evaluator
class AdvancedDREvaluator:
    def __init__(self):
        self.action_mapping = {"Mens E-Mail": 0, "Womens E-Mail": 1, "No E-Mail": 2}
        self.action_names = ["Mens E-Mail", "Womens E-Mail", "No E-Mail"]
        self.propensity_scores = None

    def estimate_propensity(self, train_df, feature_cols):
        X = train_df[feature_cols]
        y = train_df["segment"].map(self.action_mapping)

        model = cb.CatBoostClassifier(
            iterations=100,
            depth=5,
            learning_rate=0.1,
            random_seed=42,
            verbose=0,
        )
        model.fit(X, y)
        self.propensity_scores = model

    def doubly_robust(self, train_df, feature_cols, policy_probs, reward_estimates):
        actions = train_df["segment"].map(self.action_mapping).values
        rewards = train_df["visit"].values

        dm_values = (policy_probs * reward_estimates).sum(axis=1)

        if self.propensity_scores:
            behavior_probs_matrix = self.propensity_scores.predict_proba(
                train_df[feature_cols]
            )
            behavior_probs = behavior_probs_matrix[np.arange(len(actions)), actions]
        else:
            behavior_probs = 1.0 / 3.0

        policy_action_probs = policy_probs[np.arange(len(actions)), actions]
        importance_weights = policy_action_probs / (behavior_probs + 1e-10)
        importance_weights = np.clip(importance_weights, 0.1, 10.0)

        q_observed = reward_estimates[np.arange(len(actions)), actions]
        dr_values = dm_values + importance_weights * (rewards - q_observed)

        return np.mean(dr_values)

    def competition_score(self, train_df, feature_cols, policy_probs, reward_estimates):
        v_pi = self.doubly_robust(
            train_df, feature_cols, policy_probs, reward_estimates
        )

        best_value = -np.inf
        best_action = None

        for action_idx, action_name in enumerate(self.action_names):
            static_policy = np.zeros((len(train_df), 3))
            static_policy[:, action_idx] = 1.0
            value = self.doubly_robust(
                train_df, feature_cols, static_policy, reward_estimates
            )
            if value > best_value:
                best_value = value
                best_action = action_name

        score = (v_pi - best_value) / abs(best_value)
        return {
            "v_pi": v_pi,
            "v_static": best_value,
            "score": score,
            "best_static_action": best_action,
        }


### Per-Action Softmax
def per_action_softmax(rewards, temperatures):
    n_samples = rewards.shape[0]
    probs = np.zeros_like(rewards)

    for i in range(rewards.shape[1]):
        logits = rewards[:, i] / temperatures[i]
        probs[:, i] = logits

    probs_shifted = probs - probs.max(axis=1, keepdims=True)
    exp_probs = np.exp(probs_shifted)
    probs = exp_probs / exp_probs.sum(axis=1, keepdims=True)

    return probs


### Two-Level Temperature Optimization
def two_level_temperature_optimization(val_rewards, val_df, feature_cols, evaluator):

    coarse_temps = [0.01, 0.02, 0.03, 0.04, 0.05]
    best_temps = [0.03, 0.03, 0.03]
    best_score = -np.inf

    tested = 0
    for t1, t2, t3 in product(coarse_temps, repeat=3):
        tested += 1
        if tested % 20 == 0:
            print(".", end="", flush=True)

        policy = per_action_softmax(val_rewards, [t1, t2, t3])
        result = evaluator.competition_score(val_df, feature_cols, policy, val_rewards)

        if result["score"] > best_score:
            best_score = result["score"]
            best_temps = [t1, t2, t3]

    print(f"\n   Level 1 best: {best_temps}, score: {best_score:+.6f}")

    print("\nLEVEL 2: Fine-tuning...")

    fine_temps = []
    for temp in best_temps:
        fine_temps.append(
            [
                max(0.005, temp - 0.01),
                max(0.005, temp - 0.005),
                temp,
                temp + 0.005,
                temp + 0.01,
            ]
        )

    best_score_fine = best_score
    best_temps_fine = best_temps.copy()

    tested = 0
    for t1 in fine_temps[0]:
        for t2 in fine_temps[1]:
            for t3 in fine_temps[2]:
                tested += 1
                if tested % 20 == 0:
                    print(".", end="", flush=True)

                policy = per_action_softmax(val_rewards, [t1, t2, t3])
                result = evaluator.competition_score(
                    val_df, feature_cols, policy, val_rewards
                )

                if result["score"] > best_score_fine:
                    best_score_fine = result["score"]
                    best_temps_fine = [t1, t2, t3]

    print(f"\n   Level 2 best: {best_temps_fine}, score: {best_score_fine:+.6f}")

    return best_temps_fine


### Create submission file
def create_submission(submission_df):
    os.makedirs("results", exist_ok=True)
    submission_path = "results/submission.csv"
    submission_df.to_csv(submission_path, index=False)
    print(f"\nSubmission saved: {submission_path}")
    return submission_path


### Main Pipeline
def main():
    print("=" * 80)
    print("ULTIMATE SOLUTION V6 - ENHANCED CATBOOST")
    print("=" * 80)
    print(f"\nConfiguration:")
    for key, value in CONFIG.items():
        print(f"   {key:25s}: {value}")

    print("\nLoading data...")
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    print(f"  Train: {len(train_df):,}, Test: {len(test_df):,}")

    print("\nFeature Engineering V6...")
    fe = EnhancedFeatureEngineer()
    train_fe = fe.fit_transform(train_df, is_train=True)
    test_fe = fe.fit_transform(test_df, is_train=False)
    feature_cols = fe.get_feature_columns(train_fe)
    print(f"  {len(feature_cols)} features created")

    print("\nTraining Enhanced CatBoost models...")
    reward_model = EnhancedCatBoostModel(n_actions=3, config=CONFIG)
    reward_model.train(train_fe, feature_cols)

    if CONFIG["use_tta"]:
        print(f"\nPrediction with Enhanced TTA (n={CONFIG['n_tta']})...")
        rewards_train = predict_with_tta(
            reward_model, train_fe, feature_cols, n_tta=CONFIG["n_tta"]
        )
        rewards_test = predict_with_tta(
            reward_model, test_fe, feature_cols, n_tta=CONFIG["n_tta"]
        )
    else:
        print("\nPrediction...")
        rewards_train = reward_model.predict_rewards(train_fe, feature_cols)
        rewards_test = reward_model.predict_rewards(test_fe, feature_cols)

    print("\nTrain rewards:")
    for i, name in enumerate(reward_model.action_names):
        r = rewards_train[:, i]
        print(f"  {name:20s}: mean={r.mean():.4f}, std={r.std():.4f}")

    evaluator = AdvancedDREvaluator()
    evaluator.estimate_propensity(train_fe, feature_cols)

    n_train = len(train_fe)
    indices = np.arange(n_train)
    np.random.shuffle(indices)
    split_idx = int(n_train * 0.8)
    val_idx = indices[split_idx:]
    val_df = train_fe.iloc[val_idx].copy().reset_index(drop=True)
    val_rewards = rewards_train[val_idx]

    best_temps = two_level_temperature_optimization(
        val_rewards, val_df, feature_cols, evaluator
    )

    final_train_policy = per_action_softmax(rewards_train, best_temps)
    result_dr = evaluator.competition_score(
        train_fe, feature_cols, final_train_policy, rewards_train
    )

    final_test_policy = per_action_softmax(rewards_test, best_temps)

    submission = pd.DataFrame(
        {
            "id": test_df["id"],
            "p_mens_email": final_test_policy[:, 0],
            "p_womens_email": final_test_policy[:, 1],
            "p_no_email": final_test_policy[:, 2],
        }
    )

    prob_cols = ["p_mens_email", "p_womens_email", "p_no_email"]
    assert (submission[prob_cols] >= 0).all().all()
    assert (submission[prob_cols] <= 1).all().all()
    assert np.allclose(submission[prob_cols].sum(axis=1), 1.0, atol=1e-6)
    print("  All checks passed!")

    create_submission(submission)


if __name__ == "__main__":
    main()
