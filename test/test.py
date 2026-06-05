import os
import sys

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src import MathEvaluator

from src.utils.config_loader import load_config


if __name__ == '__main__':
    config=load_config()
    evaluator = MathEvaluator(config)

    evaluator.run_all_tasks()