"""
tests/test_suite.py - Suite de Verificación Rigurosa con Pytest (GP-028)
Valida propiedades matemáticas de supervivencia, consistencia de censura y latencia.
"""

import os
import sys
import pytest
import numpy as np
import polars as pl
import pandas as pd

# Asegurar path de importación tanto en ejecuciones locales como en CI Linux
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_generator import generate_survival_dataset
from src.core_engine import SurvivalAnalyticsEngine

@pytest.fixture(scope="session")
def test_dataset(tmp_path_factory):
    """Fixture que genera un dataset reducido pero representativo para tests rápidos."""
    fn = tmp_path_factory.mktemp("data") / "test_survival.parquet"
    df = generate_survival_dataset(num_records=5000, output_path=str(fn), seed=123)
    return str(fn)

def test_data_generation_contract_integrity(test_dataset):
    """Verifica la integridad de los contratos sintéticos generados."""
    df = pl.read_parquet(test_dataset)
    assert len(df) == 5000
    assert "contract_id" in df.columns
    assert "event_churn" in df.columns
    assert "duration_months" in df.columns
    
    # Duración positiva y acotada
    assert df["duration_months"].min() >= 1.0
    assert df["duration_months"].max() <= 48.0
    
    # Indicador de evento estrictamente binario
    unique_events = set(df["event_churn"].unique().to_list())
    assert unique_events.issubset({0, 1})
    
    # Existencia de censura (no todos pueden ser eventos ni todos censurados)
    event_count = df["event_churn"].sum()
    assert 500 < event_count < 4500

def test_kaplan_meier_mathematical_properties(test_dataset):
    """Verifica axiomas matemáticos del estimador de Kaplan-Meier."""
    engine = SurvivalAnalyticsEngine(data_path=test_dataset)
    km = engine.compute_kaplan_meier()
    
    # 1. En t=0, la supervivencia debe ser exactamente 1.0
    t0_row = km.filter(pl.col("timeline_months") == 0.0)
    assert len(t0_row) == 1
    assert t0_row["survival_probability"][0] == 1.0000
    assert t0_row["cumulative_churn_rate"][0] == 0.0000
    
    # 2. Las probabilidades deben estar estrictamente acotadas en [0, 1]
    assert km["survival_probability"].min() >= 0.0
    assert km["survival_probability"].max() <= 1.0
    
    # 3. Monotonicidad: S(t) es una función no-creciente en el tiempo
    surv_vals = km["survival_probability"].to_numpy()
    diffs = np.diff(surv_vals)
    # Ningún escalón puede ser positivo (S(t) nunca sube)
    assert np.all(diffs <= 1e-6), "La curva de Kaplan-Meier no es monótonamente decreciente"
    
    # 4. Intervalos de confianza Greenwood acotados
    assert km["ci_lower_95"].min() >= 0.0
    assert km["ci_upper_95"].max() <= 1.0
    # CI Lower <= S(t) <= CI Upper
    assert np.all(km["ci_lower_95"].to_numpy() <= km["survival_probability"].to_numpy() + 1e-4)
    assert np.all(km["ci_upper_95"].to_numpy() >= km["survival_probability"].to_numpy() - 1e-4)

def test_kaplan_meier_stratification(test_dataset):
    """Verifica que la estratificación por tipo de contrato refleje la física del negocio."""
    engine = SurvivalAnalyticsEngine(data_path=test_dataset)
    km_contracts = engine.compute_kaplan_meier(group_col="contract_type")
    
    segments = set(km_contracts["segment"].unique().to_list())
    assert {"Month-to-Month", "Annual", "Multi-Year"}.issubset(segments)
    
    # Al final del periodo (t=48), Multi-Year debe tener mayor supervivencia que Month-to-Month
    m2m_final = km_contracts.filter((pl.col("segment") == "Month-to-Month") & (pl.col("timeline_months") == 48.0))
    multi_final = km_contracts.filter((pl.col("segment") == "Multi-Year") & (pl.col("timeline_months") == 48.0))
    
    if len(m2m_final) > 0 and len(multi_final) > 0:
        assert multi_final["survival_probability"][0] > m2m_final["survival_probability"][0]

def test_log_rank_test_significance(test_dataset):
    """Verifica que el Log-Rank test detecte diferencias altamente significativas."""
    engine = SurvivalAnalyticsEngine(data_path=test_dataset)
    lr = engine.log_rank_test("Month-to-Month", "Multi-Year", group_col="contract_type")
    
    assert lr["chi2_statistic"] > 0
    assert lr["p_value"] < 0.001
    assert lr["statistically_significant"]

def test_cox_proportional_hazards_consistency(test_dataset):
    """Verifica consistencia estadística de los Hazard Ratios en el modelo de Cox."""
    engine = SurvivalAnalyticsEngine(data_path=test_dataset)
    cox_res = engine.fit_cox_proportional_hazards()
    
    assert len(cox_res) == 6
    features = dict(zip(cox_res["feature"].to_list(), cox_res["hazard_ratio"].to_list()))
    
    # Todos los Hazard Ratios deben ser estrictamente positivos
    for feat, hr in features.items():
        assert hr > 0.0, f"Hazard Ratio para {feat} no es positivo"
        
    # Validar dirección causal esperada
    assert features["sla_breaches"] > 1.0, "SLA breaches debería ser un factor de riesgo (HR > 1)"
    assert features["is_month_to_month"] > 1.0, "Month-to-Month debería tener mayor riesgo que contratos anuales"
    assert features["is_multi_year"] < 1.0, "Multi-Year debería ser un factor protector (HR < 1)"
    assert features["nps_score"] < 1.0, "Mayor NPS debería reducir el riesgo (HR < 1)"

def test_export_powerbi_suite_files(test_dataset, tmp_path):
    """Verifica que la exportación de archivos para Power BI genere todas las tablas."""
    engine = SurvivalAnalyticsEngine(data_path=test_dataset)
    out_dir = str(tmp_path / "export")
    exported = engine.export_powerbi_suite(output_dir=out_dir)
    
    for key, path in exported.items():
        assert os.path.exists(path), f"Artefacto exportado {path} no existe"
        assert os.path.getsize(path) > 100, f"Artefacto {path} está vacío"
