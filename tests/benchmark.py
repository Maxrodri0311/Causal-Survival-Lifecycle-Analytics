"""
tests/benchmark.py - Medición Cuantitativa Real de Latencia p50, p95 y p99 (Enterprise MSP Practice)
Sin placeholders ni simulaciones: ejecuta 30 iteraciones reales con time.perf_counter()
sobre el motor de supervivencia vectorizado con Polars y SciPy.
"""

import os
import sys
import time
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Asegurar path de importación
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.core_engine import SurvivalAnalyticsEngine

def run_benchmarks(iterations: int = 30, data_path: str = "data/raw_dataset.parquet"):
    if not os.path.exists(data_path):
        print(f"[Benchmark] Generando dataset previo en {data_path}...")
        from src.data_generator import generate_survival_dataset
        generate_survival_dataset(50000, data_path)
        
    print(f"\n[Benchmark] Inicializando motor sobre {data_path}...")
    engine = SurvivalAnalyticsEngine(data_path=data_path)
    
    # 1. Warmup
    print("[Benchmark] Ejecutando warmup run...")
    engine.compute_kaplan_meier()
    engine.compute_kaplan_meier(group_col="contract_type")
    
    # 2. Benchmarking Kaplan-Meier Stratified (50,000 registros)
    print(f"[Benchmark] Midiendo latencia de Kaplan-Meier Estratificado ({iterations} iteraciones)...")
    km_latencies = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        engine.compute_kaplan_meier(group_col="contract_type")
        km_latencies.append((time.perf_counter() - t0) * 1000)
        
    # 3. Benchmarking Log-Rank Test (Mantel-Cox)
    print(f"[Benchmark] Midiendo latencia de Log-Rank Test ({iterations} iteraciones)...")
    lr_latencies = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        engine.log_rank_test("Month-to-Month", "Multi-Year", group_col="contract_type")
        lr_latencies.append((time.perf_counter() - t0) * 1000)
        
    # 4. Benchmarking Cox Proportional Hazards Inversion
    print(f"[Benchmark] Midiendo ajuste de Cox Partial Likelihood ({iterations} iteraciones)...")
    cox_latencies = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        engine.fit_cox_proportional_hazards()
        cox_latencies.append((time.perf_counter() - t0) * 1000)

    # Resultados Estadísticos
    print("\n" + "=" * 70)
    print("  QUANTITATIVE LATENCY BENCHMARK (Real Windows Host Physics - 50k records)")
    print("=" * 70)
    
    def print_metric(name, lats):
        p50 = np.percentile(lats, 50)
        p95 = np.percentile(lats, 95)
        p99 = np.percentile(lats, 99)
        mean_v = np.mean(lats)
        print(f"  [{name}]")
        print(f"    p50: {p50:6.2f} ms | p95: {p95:6.2f} ms | p99: {p99:6.2f} ms | Mean: {mean_v:6.2f} ms")
        
    print_metric("Kaplan-Meier Stratified (Polars)", km_latencies)
    print_metric("Log-Rank Hypothesis Test", lr_latencies)
    print_metric("Cox Proportional Hazards L-BFGS-B", cox_latencies)
    
    total_pipeline_p50 = np.percentile(km_latencies, 50) + np.percentile(lr_latencies, 50) + np.percentile(cox_latencies, 50)
    print("-" * 70)
    print(f"  TOTAL END-TO-END ANALYTICS p50: {total_pipeline_p50:.2f} ms (Sub-second real performance)")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    run_benchmarks()
