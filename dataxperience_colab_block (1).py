
# -*- coding: utf-8 -*-
# dataxperience_colab_block.py
# Helper for Sections 6 & 7 on the DANE/GEIH dataset aggregated by departamento.

import numpy as np
import pandas as pd

from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.sandbox.stats.runs import runstest_1samp

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier

try:
    from xgboost import XGBRegressor, XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False


# ---- Build df_analisis_final from df_unificado (as defined in the user's notebook) ----
def build_analisis_final(df_unificado: pd.DataFrame) -> pd.DataFrame:
    poblacion_ocupada_dpto = df_unificado[df_unificado['Estado_Laboral'] == 'Ocupado'].groupby('DPTO')['FEX_C18'].sum()
    poblacion_desempleada_dpto = df_unificado[df_unificado['P744'] == 1].groupby('DPTO')['FEX_C18'].sum()
    poblacion_inactiva_dpto = df_unificado[(df_unificado['Estado_Laboral'] == 'No Ocupado') & (df_unificado['P744'] != 1)].groupby('DPTO')['FEX_C18'].sum()

    df = pd.DataFrame({
        'Poblacion_Ocupada': poblacion_ocupada_dpto,
        'Poblacion_Desempleada': poblacion_desempleada_dpto,
        'Poblacion_Inactiva': poblacion_inactiva_dpto
    }).fillna(0)

    df['Poblacion_Total'] = df['Poblacion_Ocupada'] + df['Poblacion_Desempleada'] + df['Poblacion_Inactiva']
    df['Fuerza_de_Trabajo'] = df['Poblacion_Ocupada'] + df['Poblacion_Desempleada']
    # Evitar division por cero
    df['Tasa_Desempleo'] = np.where(df['Fuerza_de_Trabajo'] > 0, (df['Poblacion_Desempleada'] / df['Fuerza_de_Trabajo']) * 100.0, np.nan)

    # Algunas features derivadas utiles
    df['Share_Ocupada'] = np.where(df['Poblacion_Total'] > 0, df['Poblacion_Ocupada'] / df['Poblacion_Total'], 0.0)
    df['Share_Desempleada'] = np.where(df['Poblacion_Total'] > 0, df['Poblacion_Desempleada'] / df['Poblacion_Total'], 0.0)
    df['Share_Inactiva'] = np.where(df['Poblacion_Total'] > 0, df['Poblacion_Inactiva'] / df['Poblacion_Total'], 0.0)
    df['Log_Poblacion_Total'] = np.log1p(df['Poblacion_Total'])
    df['Log_Fuerza_Trabajo'] = np.log1p(df['Fuerza_de_Trabajo'])

    return df


# ---- Section 6: Statistical Analysis ----
def section6_statistics(df_final: pd.DataFrame) -> dict:
    # Work on numeric columns
    num_cols = [c for c in df_final.columns if pd.api.types.is_numeric_dtype(df_final[c])]
    # Normality on the target
    y = df_final['Tasa_Desempleo'].dropna()

    # Asymmetry/Kurtosis
    skewness = float(stats.skew(y))
    kurtosis_f = float(stats.kurtosis(y, fisher=True))
    jb_stat, jb_p, _, _ = jarque_bera(y)

    # Normality tests (Shapiro can be unstable for n>5000; here n ~ 30-33, fine)
    try:
        sh_stat, sh_p = stats.shapiro(y)
    except Exception:
        sh_stat, sh_p = (np.nan, np.nan)

    try:
        k2_stat, k2_p = stats.normaltest(y, nan_policy='omit')
    except Exception:
        k2_stat, k2_p = (np.nan, np.nan)

    try:
        ad = stats.anderson(y, dist='norm')
        ad_stat = float(ad.statistic)
        ad_crit_5 = float(ad.critical_values[2])
    except Exception:
        ad_stat, ad_crit_5 = (np.nan, np.nan)

    # Homoscedasticity & independence via OLS residuals
    # Features: shares and logs
    X = df_final[['Share_Ocupada', 'Share_Desempleada', 'Share_Inactiva', 'Log_Poblacion_Total', 'Log_Fuerza_Trabajo']].copy()
    X = sm.add_constant(X, has_constant='add')
    ols_model = sm.OLS(df_final['Tasa_Desempleo'], X, missing='drop').fit()
    resid = ols_model.resid.dropna()

    # Breusch-Pagan
    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(resid, X.loc[resid.index])
    except Exception:
        bp_stat, bp_p = (np.nan, np.nan)

    # Durbin-Watson
    try:
        dw = float(durbin_watson(resid))
    except Exception:
        dw = np.nan

    # Ljung-Box (lag=10)
    try:
        lb_df = acorr_ljungbox(resid, lags=[10], return_df=True)
        lb_stat = float(lb_df['lb_stat'].iloc[-1])
        lb_p = float(lb_df['lb_pvalue'].iloc[-1])
    except Exception:
        lb_stat, lb_p = (np.nan, np.nan)

    # Runs test
    try:
        z_runs, runs_p = runstest_1samp(resid - np.median(resid))
        z_runs = float(z_runs); runs_p = float(runs_p)
    except Exception:
        z_runs, runs_p = (np.nan, np.nan)

    # Univariate feature scores (regression)
    from sklearn.feature_selection import f_regression, mutual_info_regression
    X_uni = df_final[['Poblacion_Ocupada','Poblacion_Desempleada','Poblacion_Inactiva',
                      'Poblacion_Total','Fuerza_de_Trabajo',
                      'Share_Ocupada','Share_Desempleada','Share_Inactiva',
                      'Log_Poblacion_Total','Log_Fuerza_Trabajo']].copy()
    X_uni = X_uni.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_uni = df_final['Tasa_Desempleo'].fillna(df_final['Tasa_Desempleo'].median())

    try:
        f_scores, f_p = f_regression(X_uni, y_uni)
    except Exception:
        f_scores = np.full(X_uni.shape[1], np.nan); f_p = np.full(X_uni.shape[1], np.nan)
    try:
        mi = mutual_info_regression(X_uni, y_uni, random_state=42)
    except Exception:
        mi = np.full(X_uni.shape[1], np.nan)

    uni_table = pd.DataFrame({
        "feature": X_uni.columns,
        "f_score": f_scores,
        "f_pvalue": f_p,
        "mutual_info": mi
    }).sort_values(["mutual_info","f_score"], ascending=[False, False]).reset_index(drop=True)

    # Model-based importances
    rf = RandomForestRegressor(n_estimators=400, random_state=42)
    rf.fit(X_uni, y_uni)
    imp_table = pd.DataFrame({
        "feature": X_uni.columns,
        "rf_importance": rf.feature_importances_
    }).sort_values("rf_importance", ascending=False).reset_index(drop=True)

    # RFE with LinearRegression
    rfe_sel = RFE(estimator=LinearRegression(), n_features_to_select=min(8, X_uni.shape[1]), step=1)
    rfe_sel.fit(X_uni, y_uni)
    rfe_table = pd.DataFrame({
        "feature": X_uni.columns,
        "selected": rfe_sel.support_,
        "rank": rfe_sel.ranking_
    }).sort_values(["selected","rank"], ascending=[False, True]).reset_index(drop=True)

    return {
        "normality": {
            "skewness": skewness, "kurtosis_fisher": kurtosis_f,
            "jarque_bera_stat": float(jb_stat), "jarque_bera_p": float(jb_p),
            "shapiro_stat": float(sh_stat) if not np.isnan(sh_stat) else np.nan,
            "shapiro_p": float(sh_p) if not np.isnan(sh_p) else np.nan,
            "dagostino_k2_stat": float(k2_stat) if not np.isnan(k2_stat) else np.nan,
            "dagostino_k2_p": float(k2_p) if not np.isnan(k2_p) else np.nan,
            "anderson_stat": ad_stat, "anderson_crit_5pct": ad_crit_5
        },
        "residual_diagnostics": {
            "ols_summary": ols_model.summary().as_text(),
            "breusch_pagan_stat": bp_stat, "breusch_pagan_p": bp_p,
            "durbin_watson": dw,
            "ljung_box_stat_lag10": lb_stat, "ljung_box_p_lag10": lb_p,
            "runs_test_z": z_runs, "runs_test_p": runs_p
        },
        "feature_selection": {
            "univariate_table": uni_table,
            "rf_importances": imp_table,
            "rfe_table": rfe_table
        }
    }


# ---- Section 7: Modeling (Regression for Tasa_Desempleo) ----
def section7_modeling(df_final: pd.DataFrame, test_size: float = 0.2, random_state: int = 42, top_k: int = 8) -> dict:
    y = df_final['Tasa_Desempleo'].astype(float)
    X = df_final[['Poblacion_Ocupada','Poblacion_Desempleada','Poblacion_Inactiva',
                  'Poblacion_Total','Fuerza_de_Trabajo',
                  'Share_Ocupada','Share_Desempleada','Share_Inactiva',
                  'Log_Poblacion_Total','Log_Fuerza_Trabajo']].copy()

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols)
        ],
        remainder="drop"
    )

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1e-3, max_iter=5000),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42),
        "SVR": SVR(kernel="rbf", C=1.0, gamma="scale"),
        "KNN": KNeighborsRegressor(n_neighbors=7),
        "MLP": MLPRegressor(hidden_layer_sizes=(64,32), max_iter=600, random_state=42)
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    results = []
    fitted = {}

    for name, model in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results.append({"model": name, "cv_RMSE_mean": float(-scores.mean()), "cv_RMSE_std": float(scores.std())})

    ranking = pd.DataFrame(results).sort_values("cv_RMSE_mean").reset_index(drop=True)
    best_name = ranking.iloc[0]["model"]
    best_pipe = fitted[best_name]

    y_pred = best_pipe.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "MSE": float(mean_squared_error(y_test, y_pred)),
        "RMSE": float(mean_squared_error(y_test, y_pred, squared=False)),
        "R2": float(r2_score(y_test, y_pred))
    }

    return {
        "cv_ranking": ranking,
        "best_model": best_name,
        "test_metrics": metrics,
        "best_pipeline": best_pipe
    }


# ---- Orchestrator ----
def run_sections_6_and_7(df_unificado: pd.DataFrame) -> dict:
    df_final = build_analisis_final(df_unificado).dropna(subset=["Tasa_Desempleo"]).copy()
    stats_out = section6_statistics(df_final)
    modeling_out = section7_modeling(df_final)

    # Print succinct summary for the report
    print("=== Section 6: Statistical Analysis ===")
    print("Normality (Tasa_Desempleo):")
    print({k: round(v, 4) if isinstance(v, (float,int)) and not np.isnan(v) else v for k, v in stats_out["normality"].items()})
    print("\nBreusch-Pagan p-value:", stats_out["residual_diagnostics"]["breusch_pagan_p"])
    print("Durbin-Watson:", stats_out["residual_diagnostics"]["durbin_watson"])
    print("Ljung-Box p (lag10):", stats_out["residual_diagnostics"]["ljung_box_p_lag10"])
    print("Runs test p:", stats_out["residual_diagnostics"]["runs_test_p"])

    print("\nTop 8 (univariate MI/F):")
    print(stats_out["feature_selection"]["univariate_table"].head(8))
    print("\nTop 8 (RF importances):")
    print(stats_out["feature_selection"]["rf_importances"].head(8))
    print("\nRFE selected:")
    print(stats_out["feature_selection"]["rfe_table"][stats_out["feature_selection"]["rfe_table"]["selected"]])

    print("\n=== Section 7: Modeling (Regression) ===")
    print(modeling_out["cv_ranking"])
    print("\nBest model:", modeling_out["best_model"])
    print("Test set metrics:", modeling_out["test_metrics"])

    return {"df_final": df_final, "section6": stats_out, "section7": modeling_out}
