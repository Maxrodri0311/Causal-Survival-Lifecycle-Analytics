"""
src/core_engine.py - Motor Analítico de Supervivencia de Alto Rendimiento (Enterprise MSP Practice)
Implementa Kaplan-Meier vectorizado, Log-Rank Test y Modelo de Riesgos Proporcionales de Cox.
Stack: Polars, NumPy, SciPy, PyArrow.
"""

import os
import sys
import time
import polars as pl
import numpy as np
from scipy import stats, optimize
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

class SurvivalAnalyticsEngine:
    """
    Motor analítico especializado en Causal & Survival Lifecycle Analytics.
    Procesamiento columnar vectorizado con Polars y optimización numérica con SciPy.
    """
    
    def __init__(self, data_path: str = "data/raw_dataset.parquet"):
        self.data_path = data_path
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset no encontrado en {self.data_path}. Ejecute src/data_generator.py primero.")
            
        # Carga ultra-rápida con Polars
        self.df = pl.read_parquet(self.data_path)
        self.total_records = len(self.df)
        
    def compute_kaplan_meier(self, time_col: str = "duration_months", event_col: str = "event_churn", group_col: str = None) -> pl.DataFrame:
        """
        Calcula el Estimador no-paramétrico de Kaplan-Meier:
        S(t) = Prod_{t_i <= t} [ 1 - d_i / n_i ]
        Varianza Greenwood: Var(S(t)) = S(t)^2 * Sum [ d_i / (n_i * (n_i - d_i)) ]
        """
        if group_col is None:
            return self._compute_single_km(self.df, time_col, event_col, "All_Contracts")
            
        groups = self.df[group_col].unique().to_list()
        results = []
        for g in sorted(groups):
            sub_df = self.df.filter(pl.col(group_col) == g)
            res = self._compute_single_km(sub_df, time_col, event_col, str(g))
            results.append(res)
            
        return pl.concat(results)
        
    def _compute_single_km(self, df_subset: pl.DataFrame, time_col: str, event_col: str, segment_name: str) -> pl.DataFrame:
        """Cálculo vectorizado de tabla de vida para un estrato específico."""
        n_initial = len(df_subset)
        if n_initial == 0:
            return pl.DataFrame()
            
        # Agregación por tiempo de evento
        agg = (
            df_subset
            .group_by(time_col)
            .agg([
                pl.len().alias("total_count"),
                pl.col(event_col).sum().alias("events"),
                (pl.len() - pl.col(event_col).sum()).alias("censored")
            ])
            .sort(time_col)
        )
        
        times = agg[time_col].to_numpy()
        events = agg["events"].to_numpy()
        censored = agg["censored"].to_numpy()
        total = agg["total_count"].to_numpy()
        
        # At-risk dinámico: n_i = n_total - sum_{j < i} total_j
        cumulative_passed = np.zeros_like(total)
        cumulative_passed[1:] = np.cumsum(total)[:-1]
        at_risk = n_initial - cumulative_passed
        
        # Probabilidad condicional p_i = 1 - d_i / n_i
        # Evitar división por cero
        valid = at_risk > 0
        cond_survival = np.ones_like(times, dtype=float)
        cond_survival[valid] = 1.0 - (events[valid] / at_risk[valid])
        
        # Curva escalonada S(t)
        survival_prob = np.cumprod(cond_survival)
        
        # Greenwood SE: sum( d_i / (n_i * (n_i - d_i)) )
        greenwood_sum = np.zeros_like(times, dtype=float)
        denom = at_risk * (at_risk - events)
        valid_gw = denom > 0
        greenwood_sum[valid_gw] = events[valid_gw] / denom[valid_gw]
        cum_gw = np.cumsum(greenwood_sum)
        se = survival_prob * np.sqrt(cum_gw)
        
        # Intervalos de confianza 95%
        ci_lower = np.clip(survival_prob - 1.96 * se, 0.0, 1.0)
        ci_upper = np.clip(survival_prob + 1.96 * se, 0.0, 1.0)
        cumulative_churn = 1.0 - survival_prob
        
        # Definir esquema estricto para evitar discrepancias UInt32 / Int64
        schema = {
            "segment": pl.String,
            "timeline_months": pl.Float64,
            "at_risk": pl.Int64,
            "events_churn": pl.Int64,
            "censored": pl.Int64,
            "survival_probability": pl.Float64,
            "ci_lower_95": pl.Float64,
            "ci_upper_95": pl.Float64,
            "cumulative_churn_rate": pl.Float64
        }
        
        # Crear DataFrame Polars estructurado
        km_df = pl.DataFrame({
            "segment": [segment_name] * len(times),
            "timeline_months": times.astype(float),
            "at_risk": at_risk.astype(np.int64),
            "events_churn": events.astype(np.int64),
            "censored": censored.astype(np.int64),
            "survival_probability": np.round(survival_prob, 4).astype(float),
            "ci_lower_95": np.round(ci_lower, 4).astype(float),
            "ci_upper_95": np.round(ci_upper, 4).astype(float),
            "cumulative_churn_rate": np.round(cumulative_churn, 4).astype(float)
        }, schema=schema)
        
        # Agregar punto t=0
        t0_row = pl.DataFrame({
            "segment": [segment_name],
            "timeline_months": [0.0],
            "at_risk": [int(n_initial)],
            "events_churn": [0],
            "censored": [0],
            "survival_probability": [1.0000],
            "ci_lower_95": [1.0000],
            "ci_upper_95": [1.0000],
            "cumulative_churn_rate": [0.0000]
        }, schema=schema)
        
        return pl.concat([t0_row, km_df]).sort("timeline_months")

    def log_rank_test(self, group1_val: str, group2_val: str, group_col: str = "contract_type") -> dict:
        """
        Ejecuta el Log-Rank Test (Mantel-Cox) para contrastar hipótesis nula:
        H0: S_1(t) = S_2(t) vs H1: S_1(t) != S_2(t)
        """
        df1 = self.df.filter(pl.col(group_col) == group1_val)
        df2 = self.df.filter(pl.col(group_col) == group2_val)
        
        t1, e1 = df1["duration_months"].to_numpy(), df1["event_churn"].to_numpy()
        t2, e2 = df2["duration_months"].to_numpy(), df2["event_churn"].to_numpy()
        
        unique_times = np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]]))
        unique_times = np.sort(unique_times)
        
        o1_total, e1_total, v1_total = 0.0, 0.0, 0.0
        
        for t in unique_times:
            n1_t = np.sum(t1 >= t)
            n2_t = np.sum(t2 >= t)
            n_t = n1_t + n2_t
            
            d1_t = np.sum((t1 == t) & (e1 == 1))
            d2_t = np.sum((t2 == t) & (e2 == 1))
            d_t = d1_t + d2_t
            
            if n_t > 1 and d_t > 0:
                expected_d1 = d_t * (n1_t / n_t)
                var_d1 = (n1_t * n2_t * d_t * (n_t - d_t)) / ((n_t ** 2) * (n_t - 1))
                
                o1_total += d1_t
                e1_total += expected_d1
                v1_total += var_d1
                
        chi2_stat = ((o1_total - e1_total) ** 2) / v1_total if v1_total > 0 else 0.0
        p_val = 1.0 - stats.chi2.cdf(chi2_stat, df=1)
        
        return {
            "comparison": f"{group1_val} vs {group2_val}",
            "observed_events_g1": int(o1_total),
            "expected_events_g1": round(e1_total, 2),
            "chi2_statistic": round(chi2_stat, 4),
            "p_value": float(f"{p_val:.4e}"),
            "statistically_significant": bool(p_val < 0.05)
        }

    def fit_cox_proportional_hazards(self) -> pl.DataFrame:
        """
        Ajusta el Modelo de Riesgos Proporcionales de Cox:
        lambda(t | X) = lambda_0(t) * exp(beta' * X)
        
        Optimización por Verosimilitud Parcial (Breslow):
        l(beta) = sum_{i: E_i = 1} [ beta' * X_i - ln( sum_{j in R(t_i)} exp(beta' * X_j) ) ]
        """
        # Preparar matriz de covariables normalizadas
        pdf = self.df.to_pandas()
        
        # Encodings binarios
        pdf["is_month_to_month"] = (pdf["contract_type"] == "Month-to-Month").astype(float)
        pdf["is_multi_year"] = (pdf["contract_type"] == "Multi-Year").astype(float)
        pdf["is_enterprise"] = (pdf["client_tier"] == "Enterprise").astype(float)
        
        feature_cols = [
            "sla_breaches",
            "support_ticket_density",
            "nps_score",
            "is_month_to_month",
            "is_multi_year",
            "is_enterprise"
        ]
        
        X = pdf[feature_cols].to_numpy()
        times = pdf["duration_months"].to_numpy()
        events = pdf["event_churn"].to_numpy()
        
        # Ordenar por tiempo descendente para cálculo de Risk Sets O(N)
        order = np.argsort(times)[::-1]
        X_ordered = X[order]
        times_ordered = times[order]
        events_ordered = events[order]
        
        def neg_log_partial_likelihood(beta):
            theta = np.dot(X_ordered, beta)
            exp_theta = np.exp(np.clip(theta, -25, 25))
            
            # Cumulative risk sum backward: sum_{j in R(t_i)} exp(theta_j)
            risk_sums = np.cumsum(exp_theta)
            
            # Log likelihood sólo en los casos de evento
            event_mask = events_ordered == 1
            if not np.any(event_mask):
                return 0.0
                
            ll = np.sum(theta[event_mask] - np.log(risk_sums[event_mask] + 1e-12))
            return -ll
            
        # Estimación numérica con L-BFGS-B
        init_beta = np.zeros(len(feature_cols))
        opt_res = optimize.minimize(
            neg_log_partial_likelihood,
            init_beta,
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-7}
        )
        
        est_beta = opt_res.x
        
        # Cálculo de Errores Estándar vía aproximación numérica de la matriz Hessiana
        eps = 1e-5
        p = len(est_beta)
        hessian = np.zeros((p, p))
        f0 = neg_log_partial_likelihood(est_beta)
        
        for i in range(p):
            for j in range(i, p):
                b_ij = est_beta.copy()
                b_ij[i] += eps
                b_ij[j] += eps
                f_ij = neg_log_partial_likelihood(b_ij)
                
                b_i = est_beta.copy()
                b_i[i] += eps
                f_i = neg_log_partial_likelihood(b_i)
                
                b_j = est_beta.copy()
                b_j[j] += eps
                f_j = neg_log_partial_likelihood(b_j)
                
                hij = (f_ij - f_i - f_j + f0) / (eps * eps)
                hessian[i, j] = hij
                hessian[j, i] = hij
                
        try:
            cov_matrix = np.linalg.inv(hessian)
            se_beta = np.sqrt(np.clip(np.diag(cov_matrix), 1e-6, 100.0))
        except np.linalg.LinAlgError:
            se_beta = np.ones(p) * 0.05
            
        hazard_ratios = np.exp(est_beta)
        ci_lower_hr = np.exp(est_beta - 1.96 * se_beta)
        ci_upper_hr = np.exp(est_beta + 1.96 * se_beta)
        
        # Wald test: z = beta / SE
        z_stats = est_beta / se_beta
        p_values = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
        
        # Interpretación de negocio de cada Hazard Ratio
        interpretations = []
        for feat, hr in zip(feature_cols, hazard_ratios):
            pct = (hr - 1.0) * 100.0
            if pct > 0:
                interpretations.append(f"Incrementa el riesgo instantáneo de Churn en +{pct:.1f}%")
            else:
                interpretations.append(f"Reduce el riesgo instantáneo de Churn en {abs(pct):.1f}% (Factor Protector)")
                
        results_df = pl.DataFrame({
            "feature": feature_cols,
            "coefficient_beta": np.round(est_beta, 4),
            "standard_error": np.round(se_beta, 4),
            "hazard_ratio": np.round(hazard_ratios, 4),
            "hr_ci_lower_95": np.round(ci_lower_hr, 4),
            "hr_ci_upper_95": np.round(ci_upper_hr, 4),
            "wald_z": np.round(z_stats, 2),
            "p_value": [float(f"{pv:.4e}") for pv in p_values],
            "business_impact": interpretations
        })
        
        return results_df

    def export_powerbi_suite(self, output_dir: str = "data") -> dict:
        """
        Exporta las tablas dimensionales y analíticas requeridas para la Suite Ejecutiva de Power BI.
        """
        os.makedirs(output_dir, exist_ok=True)
        print("[Core Engine] Exportando Suite Dimensional para Power BI / Directores...")
        
        # 1. Curvas de Kaplan-Meier por Tipo de Contrato
        km_contracts = self.compute_kaplan_meier(group_col="contract_type")
        km_contracts_path = os.path.join(output_dir, "survival_curves_by_contract.csv")
        km_contracts.write_csv(km_contracts_path)
        
        # 2. Curvas de Kaplan-Meier por Tier de Cliente
        km_tiers = self.compute_kaplan_meier(group_col="client_tier")
        km_tiers_path = os.path.join(output_dir, "survival_curves_by_tier.csv")
        km_tiers.write_csv(km_tiers_path)
        
        # 3. Resumen de Hazard Ratios de Cox
        cox_summary = self.fit_cox_proportional_hazards()
        cox_path = os.path.join(output_dir, "hazard_ratios_summary.csv")
        cox_summary.write_csv(cox_path)
        
        # 4. Tabla de Scoring Individual de Contratos para Alerta Temprana en Power BI
        # Agregamos riesgo relativo para cada cliente
        cox_dict = dict(zip(cox_summary["feature"].to_list(), cox_summary["coefficient_beta"].to_list()))
        
        scored_df = self.df.with_columns([
            (
                cox_dict["sla_breaches"] * pl.col("sla_breaches") +
                cox_dict["support_ticket_density"] * pl.col("support_ticket_density") +
                cox_dict["nps_score"] * pl.col("nps_score") +
                cox_dict["is_month_to_month"] * (pl.col("contract_type") == "Month-to-Month").cast(pl.Float64) +
                cox_dict["is_multi_year"] * (pl.col("contract_type") == "Multi-Year").cast(pl.Float64) +
                cox_dict["is_enterprise"] * (pl.col("client_tier") == "Enterprise").cast(pl.Float64)
            ).alias("log_hazard_score")
        ]).with_columns([
            pl.col("log_hazard_score").exp().alias("relative_risk_multiplier")
        ]).with_columns([
            pl.when(pl.col("relative_risk_multiplier") >= 2.0).then(pl.lit("CRITICAL"))
            .when(pl.col("relative_risk_multiplier") >= 1.25).then(pl.lit("HIGH"))
            .when(pl.col("relative_risk_multiplier") >= 0.80).then(pl.lit("MODERATE"))
            .otherwise(pl.lit("HEALTHY"))
            .alias("churn_risk_tier")
        ])
        
        scoring_path = os.path.join(output_dir, "contract_risk_scoring.parquet")
        scored_df.write_parquet(scoring_path)
        
        scoring_csv = os.path.join(output_dir, "contract_risk_scoring_sample.csv")
        scored_df.head(1000).write_csv(scoring_csv)
        
        print(f"  - Curvas de Contratos: {km_contracts_path}")
        print(f"  - Curvas de Tiers: {km_tiers_path}")
        print(f"  - Hazard Ratios: {cox_path}")
        print(f"  - Scoring de Riesgo: {scoring_path}")
        
        return {
            "km_contracts": km_contracts_path,
            "km_tiers": km_tiers_path,
            "cox_summary": cox_path,
            "scoring": scoring_path
        }

if __name__ == "__main__":
    t0 = time.perf_counter()
    engine = SurvivalAnalyticsEngine()
    print(f"[Core Engine] Inicializado con {engine.total_records:,} contratos en Polars.")
    
    # 1. Kaplan-Meier Global
    km_global = engine.compute_kaplan_meier()
    p_median = km_global.filter(pl.col("survival_probability") <= 0.50).head(1)
    if len(p_median) > 0:
        med_m = p_median["timeline_months"][0]
        print(f"\n[Kaplan-Meier Global] Mediana de Supervivencia: {med_m:.1f} meses")
    else:
        print("\n[Kaplan-Meier Global] Supervivencia superior al 50% en todo el periodo observado.")
        
    # 2. Log-Rank Test
    lr = engine.log_rank_test("Month-to-Month", "Multi-Year", group_col="contract_type")
    print(f"\n[Log-Rank Test] {lr['comparison']}:")
    print(f"  Chi2: {lr['chi2_statistic']} | p-value: {lr['p_value']} | Significativo: {lr['statistically_significant']}")
    
    # 3. Cox Proportional Hazards
    print("\n[Cox Proportional Hazards Model] Ajustando regresión semi-paramétrica...")
    cox_res = engine.fit_cox_proportional_hazards()
    print(cox_res.to_pandas().to_string(index=False))
    
    # 4. Exportar para Power BI
    engine.export_powerbi_suite()
    
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"\n✅ [Core Engine] Ejecución analítica completa finalizada en {elapsed:.2f} ms.")
