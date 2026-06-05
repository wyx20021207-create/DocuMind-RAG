import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation.evaluator import MathEvaluator
from src.utils.config_loader import load_config


def main():
    config = load_config()
    evaluator = MathEvaluator(config)
    evaluator.run_task("math_rag_v23", config["test"]["task"]["math_rag_v23"])


if __name__ == "__main__":
    main()
