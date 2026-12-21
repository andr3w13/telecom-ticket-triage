from .experiment import calibrate
from .kb import run_build_kb

if __name__ == "__main__":
    run_build_kb()
    comparison, rows = calibrate()
    metrics = comparison["Без подсказки"]
    print("Запросов dev:", len(rows))
    print("Recall@5:", round(metrics["recall@5"], 4))
    print("Порог:", round(metrics["refusal"]["suggested_threshold"], 6))
