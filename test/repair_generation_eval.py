import argparse
import json
import os
import sys
import time
from copy import deepcopy


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation.evaluator import MathEvaluator
from src.pipeline.chat_pipeline import ChatPipeline
from src.utils.config_loader import load_config


RESULT_FILES = {
    "original": "test/result/RAG/Test_200_gpt_judge_original.json",
    "baseline_hybrid": "test/result/RAG/Test_200_gpt_judge_baseline_hybrid.json",
    "math_rag_v23": "test/result/RAG/Test_200_gpt_judge_math_rag_v23.json",
}

PIPELINE_CACHE = {}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    tmp_path = f"{path}.tmp"
    for attempt in range(5):
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            os.replace(tmp_path, path)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)


def has_judge(field_data):
    judge = field_data.get("openai", {})
    return bool(judge.get("reasoning") and judge.get("scores"))


def retrieve_contexts(config, task_cfg, query):
    key = (task_cfg.get("collection_name"), task_cfg.get("block_aggregate", False))
    if key not in PIPELINE_CACHE:
        run_config = deepcopy(config)
        run_config["retriever"] = deepcopy(config.get("retriever", {}))
        run_config["retriever"]["collection_name"] = task_cfg.get("collection_name")
        run_config["retriever"]["block_aggregate"] = task_cfg.get("block_aggregate", False)
        PIPELINE_CACHE[key] = ChatPipeline(config=run_config, query="")

    pipeline = PIPELINE_CACHE[key]
    pipeline.query = query
    if pipeline.block_aggregate:
        return pipeline.block_aggregator.retrieve_and_aggregate(query=query)

    nodes = pipeline.retriever.retrieve(query=query)
    _, contexts = pipeline.reranker.rerank(query=query, nodes=nodes)
    return contexts


def generate_with_fallbacks(generator, query, contexts):
    context_variants = [contexts]
    if contexts:
        context_variants.extend([contexts[:2], contexts[:1], []])

    seen = set()
    for variant in context_variants:
        key = tuple(variant)
        if key in seen:
            continue
        seen.add(key)
        for _ in range(2):
            response = generator.generate(query=query, contexts=variant)
            if response:
                return response, variant
    return "", contexts


def repair_field(field, limit=None, ids=None, force_judge=False):
    config = load_config()
    evaluator = MathEvaluator(config)
    dataset = load_json(config["test"]["test_file_path"])
    path = RESULT_FILES[field]
    results = load_json(path)

    task_cfg = None
    if field != "original":
        task_cfg = config["test"]["task"][field]

    repaired = 0
    considered = 0

    for entry in results:
        entry_id = entry.get("id")
        if ids and entry_id not in ids:
            continue

        field_data = entry.get(field, {})
        response = field_data.get("response", "")
        missing_response = not bool(response)
        missing_judge = not has_judge(field_data)

        if not (missing_response or missing_judge or force_judge):
            continue

        considered += 1
        if limit is not None and repaired >= limit:
            break

        query = entry.get("query", "")
        ref_answer = dataset[entry_id - 1].get("answer_text", "") if entry_id else ""
        contexts = field_data.get("contexts", [])

        if field == "original":
            contexts = []
            if missing_response:
                response = evaluator._run_original_model(query)
                field_data["response"] = response
                entry["answer"] = response
        else:
            if not contexts:
                contexts = retrieve_contexts(config, task_cfg, query)
                field_data["contexts"] = contexts
            if missing_response:
                response, contexts = generate_with_fallbacks(evaluator.generator, query, contexts)
                field_data["contexts"] = contexts
                field_data["response"] = response
                entry["answer"] = response

        if force_judge or missing_judge or missing_response:
            field_data["openai"] = evaluator._call_openai_judge(
                query=query,
                contexts=contexts,
                model_answer=response,
                ref_answer=ref_answer,
            )

        entry[field] = field_data
        repaired += 1
        save_json(path, results)
        print(f"repaired {field} id={entry_id} response_len={len(response or '')}")

    print(f"done field={field} repaired={repaired} considered={considered} path={path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--field",
        choices=["original", "baseline_hybrid", "math_rag_v23", "all"],
        required=True,
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", default="")
    parser.add_argument("--force-judge", action="store_true")
    args = parser.parse_args()

    ids = {int(x) for x in args.ids.split(",") if x.strip()} if args.ids else None
    fields = ["original", "baseline_hybrid", "math_rag_v23"] if args.field == "all" else [args.field]
    for field in fields:
        repair_field(field, limit=args.limit, ids=ids, force_judge=args.force_judge)


if __name__ == "__main__":
    main()
