"""
src/data_generator.py - Motor Estocástico de Datos de Supervivencia (50,000+ Contratos)
Modela la física matemática de supervivencia con censura por derecha para Enterprise MSP Practice.
Stack: NumPy, Pandas, PyArrow, Polars compatible.
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

def generate_survival_dataset(num_records: int = 50000, output_path: str = "data/raw_dataset.parquet", seed: int = 42) -> pd.DataFrame:
    """
    Genera un dataset estocástico de supervivencia para contratos de servicios tecnológicos B2B.
    
    Física del Modelo:
    - Riesgo instantáneo de Cox: lambda_i = lambda_0 * exp(beta' * X_i)
    - Tiempo latente de fallo (Weibull/Exponencial): T_i = (-ln(U_i) / lambda_i) ** (1 / gamma)
    - Tiempo de censura administrativa por cierre de estudio: C_i ~ Uniform(6, 48)
    - Duración observada: Y_i = min(T_i, C_i, 48)
    - Indicador de fallo: E_i = I(T_i <= C_i y T_i <= 48)
    """
    print(f"[Data Generator] Generando {num_records:,} contratos B2B con censura por derecha para Enterprise MSP Practice...")
    start_time = time.time()
    np.random.seed(seed)
    
    # 1. Identificadores de contrato y cliente
    contract_ids = [f"CTR-{100000 + i}" for i in range(num_records)]
    client_ids = [f"CLI-{np.random.randint(1000, 15000):05d}" for _ in range(num_records)]
    
    # 2. Segmentación de Clientes y Tipos de Contrato
    tiers = ["Enterprise", "Mid-Market", "SMB"]
    tier_probs = [0.15, 0.35, 0.50]
    client_tier = np.random.choice(tiers, size=num_records, p=tier_probs)
    
    contract_types = ["Month-to-Month", "Annual", "Multi-Year"]
    contract_probs = [0.35, 0.45, 0.20]
    contract_type = np.random.choice(contract_types, size=num_records, p=contract_probs)
    
    # 3. Covariables de Negocio y Calidad de Servicio
    sla_breaches = np.random.poisson(lam=0.75, size=num_records)
    sla_breaches = np.clip(sla_breaches, 0, 6)
    
    support_ticket_density = np.round(np.random.gamma(shape=2.2, scale=1.1, size=num_records), 2)
    support_ticket_density = np.clip(support_ticket_density, 0.2, 10.0)
    
    nps_score = np.round(np.random.normal(loc=7.4, scale=1.7, size=num_records), 1)
    nps_score = np.clip(nps_score, 1.0, 10.0)
    
    # MRR según el tier del cliente
    mrr = np.zeros(num_records, dtype=float)
    for i, t in enumerate(client_tier):
        if t == "Enterprise":
            mrr[i] = np.random.uniform(15000, 45000)
        elif t == "Mid-Market":
            mrr[i] = np.random.uniform(4000, 14000)
        else:
            mrr[i] = np.random.uniform(1200, 3800)
    mrr = np.round(mrr, 2)
    
    # 4. Generación del Tiempo de Fallo Estocástico según Cox
    # Baseline hazard
    lambda_0 = 0.018
    gamma = 1.12 # Parámetro de forma Weibull levemente acelerado
    
    # Ponderadores causales (Log-Hazard Ratios)
    is_m2m = (contract_type == "Month-to-Month").astype(float)
    is_multi = (contract_type == "Multi-Year").astype(float)
    is_enterprise = (client_tier == "Enterprise").astype(float)
    
    log_hazard = (
        0.52 * sla_breaches +
        0.26 * (support_ticket_density - 2.5) -
        0.24 * (nps_score - 7.0) +
        0.88 * is_m2m -
        0.72 * is_multi -
        0.38 * is_enterprise
    )
    
    # Tasa de riesgo individual
    hazard_i = lambda_0 * np.exp(log_hazard)
    
    # Simulación de tiempo de vida mediante inversión de Weibull
    uniform_rv = np.random.uniform(1e-5, 1.0 - 1e-5, size=num_records)
    true_event_time = (-np.log(uniform_rv) / hazard_i) ** (1.0 / gamma)
    
    # Tiempo de censura administrativa (estudio acotado a 48 meses)
    censoring_time = np.random.uniform(6.0, 52.0, size=num_records)
    
    # Duración observada y evento de fallo
    duration_months = np.minimum(true_event_time, censoring_time)
    duration_months = np.minimum(duration_months, 48.0)
    duration_months = np.maximum(1.0, np.round(duration_months, 1))
    
    # Evento = 1 si el evento ocurrió antes de la censura y dentro del periodo de 48 meses
    event_churn = ((true_event_time <= censoring_time) & (true_event_time <= 48.0)).astype(int)
    
    # 5. Construcción del DataFrame
    df = pd.DataFrame({
        "contract_id": contract_ids,
        "client_id": client_ids,
        "client_tier": client_tier,
        "contract_type": contract_type,
        "duration_months": duration_months,
        "event_churn": event_churn,
        "sla_breaches": sla_breaches,
        "support_ticket_density": support_ticket_density,
        "nps_score": nps_score,
        "monthly_recurring_revenue": mrr
    })
    
    # 6. Guardar en Parquet y CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    csv_path = output_path.replace(".parquet", ".csv")
    df.to_csv(csv_path, index=False)
    
    elapsed = time.time() - start_time
    churn_rate = (df["event_churn"].sum() / len(df)) * 100.0
    censored_rate = 100.0 - churn_rate
    
    print(f"[Data Generator] ✅ Generación completada con éxito en {elapsed:.2f}s:")
    print(f"  - Total Registros: {len(df):,}")
    print(f"  - Eventos de Churn: {df['event_churn'].sum():,} ({churn_rate:.1f}%)")
    print(f"  - Datos Censurados por Derecha: {(df['event_churn'] == 0).sum():,} ({censored_rate:.1f}%)")
    print(f"  - Duración Media Observada: {df['duration_months'].mean():.1f} meses (p50: {df['duration_months'].median():.1f}m)")
    print(f"  - Parquet: {output_path} | CSV: {csv_path}")
    
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generador de Supervivencia Estocástica - Enterprise MSP Practice")
    parser.add_argument("--records", type=int, default=50000, help="Número de contratos a simular")
    parser.add_argument("--output", type=str, default="data/raw_dataset.parquet", help="Ruta del archivo Parquet")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para reproducibilidad")
    args = parser.parse_args()
    
    generate_survival_dataset(args.records, args.output, args.seed)
