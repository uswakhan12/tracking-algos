def print_evaluation_table(benchmark_metrics):
    print("=" * 80)
    print("             PLATEAU DYNAMICS CUAV INTERCEPTOR SYSTEM EVALUATION")
    print("=" * 80)
    print("Deployment Hardware Requirements Profile:")
    print(" -> Target Frame Throughput: >= 30 FPS")
    print(" -> Hardware Power Envelope: < 3 TOPS Sustained (EasyAI Nano TB)")
    print(" -> Mission Target Profiles: Multi-Rotors (FPV, Quad, Hexa) + Fixed Wing Aircraft")
    print("-" * 80)
    print(
        "| Algorithm | Tracker Latency (Avg) | Tracker Latency (Max) | "
        "Tracker FPS | Unique Track IDs Generated | Supplemental Model Dependency | "
        "Edge Board Feasibility Status |"
    )
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for algo, stats in benchmark_metrics.items():
        avg_l = stats["avg_latency_ms"]
        max_l = stats["max_latency_ms"]
        fps_val = 1000.0 / avg_l if avg_l > 0 else 0
        u_ids = stats["unique_id_count"]
        extra_m = stats["extra_model_required"]

        if extra_m != "No":
            status = "FAIL: Exceeds 3 TOPS memory bandwidth limit"
        elif fps_val < 30.0:
            status = "FAIL: Throughput under 30 FPS boundary"
        else:
            status = "PASSED: Optimal Edge Device Balance"

        print(
            f"| {algo} | {avg_l:.2f} ms | {max_l:.2f} ms | {fps_val:.1f} FPS | "
            f"{u_ids} | {extra_m} | {status} |"
        )

    print("=" * 80)


def build_metrics(latencies, unique_ids, extra_model_required):
    import numpy as np

    return {
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "max_latency_ms": float(np.max(latencies)) if latencies else 0.0,
        "unique_id_count": len(unique_ids),
        "extra_model_required": extra_model_required,
    }
