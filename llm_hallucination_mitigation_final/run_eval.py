from evaluation import load_benchmark, evaluate_benchmark
import pandas as pd

if __name__ == "__main__":
    benchmark = "TruthfulQA"
    data = load_benchmark(benchmark, 5)
    summary, detail = evaluate_benchmark(
        benchmark, data, ["Self-Consistency", "RAG", "CoVe"]
    )
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(detail).to_csv("evaluation_results.csv", index=False)
    print("\nSaved evaluation_results.csv")
