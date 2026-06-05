# src/evaluation/evaluator.py
import json
import os
import time
import logging
import requests
from typing import List, Dict, Any, Optional
from openai import OpenAI

# 导入组件
from src.pipeline.chat_pipeline import ChatPipeline
from src.rag.generator import Generator
from src.utils.config_loader import load_config

class MathEvaluator:
    def __init__(self, config):
        """config 由 load_config() 返回"""
        self.full_config = config
        self.test_cfg = self.full_config.get("test", {})
        self.judge_cfg = self.test_cfg.get("judgement_model", {})
        self.max_retries = self.test_cfg.get("max_retries", 3)
        self.JUDGE_SYSTEM_PROMPT = self.judge_cfg.get("JUDGE_SYSTEM_PROMPT", "")
        self.test_file_path = self.test_cfg.get("test_file_path")
        
        # 初始化裁判客户端
        self._init_judges()
        
        # 基础输出目录（从 output_path 提取目录）
        self.output_path = self.test_cfg.get("output_path",
                                             f"./test/result/{self.test_file_path.split('/')[-1]}")
        self.output_dir = os.path.dirname(self.output_path)
        os.makedirs(self.output_dir, exist_ok=True)
        self.output_filename_base = os.path.splitext(os.path.basename(self.output_path))[0]
        self.generator = Generator(self.full_config.get("generator", {}))

    def _init_judges(self):
        """初始化不同裁判模型的客户端"""
        self.judge_providers = self.judge_cfg.get("providers", ["DeepSeek", "GLM"])

        # OpenAI 裁判
        openai_info = self.judge_cfg.get("OpenAI", {})
        self.openai_api_key = openai_info.get("OPENAI_API_KEY")
        self.openai_base_url = openai_info.get("url", "https://api.openai.com/v1")
        self.openai_client = OpenAI(
            api_key=self.openai_api_key,
            base_url=self.openai_base_url
        )
        self.openai_model = openai_info.get("model", "gpt-5.4-mini")
        self.openai_temperature = openai_info.get("temperature", 0.1)

        # DeepSeek 裁判
        ds_info = self.judge_cfg.get("DeepSeek", {})
        self.ds_client = OpenAI(
            api_key=ds_info.get("DEEPSEEK_API_KEY"),
            base_url=ds_info.get("url")
        )
        
        # GLM 裁判
        self.glm_info = self.judge_cfg.get("GLM", {})
        self.glm_url = self.glm_info.get("url")
        self.glm_auth = self.glm_info.get("GLM_Authorization")
        self.glm_model=self.glm_info.get("model")

    def _build_judge_prompt(self, query, contexts, model_answer, ref_answer) -> str:
        return f"""
        -【题目】: {query}
        -【参考答案（仅供裁判参考，非模型输出）】: {ref_answer}
        -【参考资料（仅供裁判参考，非模型输出）】: {contexts}
        -【待评测的模型回答（必须以此为准）】: {model_answer}"""

    def _parse_judge_response(self, response) -> Dict:
        if isinstance(response, dict):
            if "scores" in response:
                return response
            if "choices" in response:
                content = response["choices"][0]["message"]["content"]
                return json.loads(content)

        if isinstance(response, str):
            return json.loads(response)

        if hasattr(response, "output_text"):
            return json.loads(response.output_text)

        if hasattr(response, "choices"):
            return json.loads(response.choices[0].message.content)

        raise TypeError(f"Unsupported judge response type: {type(response).__name__}")

    def _extract_responses_text(self, response: Dict) -> str:
        if response.get("output_text"):
            return response["output_text"]

        chunks = []
        for item in response.get("output", []):
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    chunks.append(part.get("text", ""))
        return "".join(chunks).strip()

    def _parse_json_text(self, text: str) -> Dict:
        text = (text or "").strip()
        if text.startswith("```"):
            text = text.strip("`").strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(text[start:end + 1])
            raise

    def _call_openai_judge(self, query, contexts, model_answer, ref_answer) -> Dict:
        """调用 OpenAI 作为裁判，返回 JSON 字典"""
        user_prompt = self._build_judge_prompt(query, contexts, model_answer, ref_answer)
        response_url = f"{self.openai_base_url.rstrip('/')}/responses"
        prompt = (
            f"{self.JUDGE_SYSTEM_PROMPT}\n\n"
            f"{user_prompt}\n\n"
            "只输出一个合法 JSON 对象，不要 Markdown。格式必须为："
            '{"reasoning":"简短评分理由","scores":{"correctness":0,"faithfulness":0,'
            '"answer_relevance":0,"context_relevance":0}}'
            " reasoning 字段只写中文短句，不要写 LaTeX，不要包含反斜杠。"
        )
        headers = {
            "Authorization": f"Bearer {self.openai_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.openai_model,
            "input": prompt,
            "max_output_tokens": 1200
        }

        for attempt in range(self.max_retries):
            try:
                res = requests.post(response_url, headers=headers, json=payload, timeout=120)
                res.raise_for_status()
                if "application/json" not in res.headers.get("content-type", ""):
                    raise ValueError(f"OpenAI Responses returned non-JSON: {res.text[:120]}")
                content = self._extract_responses_text(res.json())
                return self._parse_json_text(content)
            except Exception as e:
                logging.error(f"OpenAI Judge 失败 (尝试 {attempt+1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(10)
                else:
                    return {}

    def _call_deepseek_judge(self, query, contexts, model_answer, ref_answer) -> Dict:
        """调用 DeepSeek 作为裁判，返回 JSON 字典"""
        user_prompt = self._build_judge_prompt(query, contexts, model_answer, ref_answer)
        
        for attempt in range(self.max_retries):
            try:
                response = self.ds_client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": self.JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.3
                )
                return json.loads(response.choices[0].message.content)
            except Exception as e:
                logging.error(f"DeepSeek Judge 失败 (尝试 {attempt+1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(10)
                else:
                    return {}

    def _call_glm_judge(self, query, contexts, model_answer, ref_answer) -> Dict:
        """调用 GLM 作为裁判，返回 JSON 字典"""
        user_prompt = self._build_judge_prompt(query, contexts, model_answer, ref_answer)

        headers = {"Authorization": f"Bearer {self.glm_auth}", "Content-Type": "application/json"}
        payload = {
            "model": self.glm_model,
            "messages": [
                {"role": "system", "content": self.JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "response_format": {"type": "json_object"}
        }
        
        for attempt in range(self.max_retries):
            try:
                res = requests.post(self.glm_url, json=payload, headers=headers, timeout=60)
                res.raise_for_status()
                content = res.json()['choices'][0]['message']['content']
                # 确保返回的是可解析的 JSON 字符串
                return json.loads(content) if isinstance(content, str) else content
            except Exception as e:
                logging.error(f"GLM Judge 失败 (尝试 {attempt+1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(10)
                else:
                    return {}

    def _call_judges(self, query, contexts, model_answer, ref_answer) -> Dict[str, Dict]:
        judge_scores = {}
        for provider in self.judge_providers:
            provider_key = str(provider).lower()
            if provider_key == "openai":
                judge_scores["openai"] = self._call_openai_judge(query, contexts, model_answer, ref_answer)
            elif provider_key == "deepseek":
                judge_scores["deepseek"] = self._call_deepseek_judge(query, contexts, model_answer, ref_answer)
            elif provider_key == "glm":
                judge_scores["GLM"] = self._call_glm_judge(query, contexts, model_answer, ref_answer)
            else:
                logging.warning(f"未知裁判模型 provider: {provider}")
        return judge_scores

    def _run_original_model(self, query: str) -> str:
        try:
            return self.generator.generate(query=query) or ""
        except Exception as e:
            logging.error(f"Original model 运行失败: {e}")
            return f"错误: {str(e)}"

    def _load_existing_results(self, output_file: str, last_index: int, total: int) -> tuple:
        results = []
        if os.path.exists(output_file):
            with open(output_file, 'r', encoding='utf-8') as f:
                existing = json.load(f)
            if isinstance(existing, list):
                if last_index <= 1 and existing:
                    completed_ids = [item.get('id', 0) for item in existing if item.get('id', 0)]
                    if completed_ids:
                        last_index = max(completed_ids) + 1
                results = [item for item in existing if item.get('id', 0) < last_index]
        if last_index > total:
            logging.info(f"输出文件已包含 {total} 条结果，跳过: {output_file}")
        return results, last_index

    def run_original(self, last_index: int = 1):
        logging.info("开始评测任务: original")

        with open(self.test_file_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        output_file = os.path.join(self.output_dir, f"{self.output_filename_base}_original.json")

        results, last_index = self._load_existing_results(output_file, last_index, len(dataset))
        if last_index > len(dataset):
            return

        for i, item in enumerate(dataset[last_index-1:], start=last_index):
            query = item['query']
            ref_answer = item.get('answer_text', "")

            logging.info(f"[original] 评测 [{i}/{len(dataset)}]: {query[:30]}...")

            answer = self._run_original_model(query)
            contexts = []
            judge_scores = self._call_judges(query, contexts, answer, ref_answer)

            entry = {
                "id": i,
                "query": query,
                "answer": answer,
                "original": {
                    "response": answer,
                    **judge_scores
                }
            }
            results.append(entry)

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)

        logging.info(f"任务 original 完成，结果保存至: {output_file}")

    def run_task(self, task_name: str, task_config: Dict[str, Any], last_index: int = 1):
        return self._run_task_reused_pipeline(task_name, task_config, last_index)

    def _run_task_reused_pipeline(self, task_name: str, task_config: Dict[str, Any], last_index: int = 1):
        logging.info(f"开始评测任务: {task_name}")

        with open(self.test_file_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        output_file = os.path.join(self.output_dir, f"{self.output_filename_base}_{task_name}.json")
        results, last_index = self._load_existing_results(output_file, last_index, len(dataset))
        if last_index > len(dataset):
            return

        run_config = self.full_config.copy()
        run_config['retriever'] = self.full_config.get('retriever', {}).copy()
        run_config['retriever']['collection_name'] = task_config.get('collection_name')
        run_config['retriever']['block_aggregate'] = task_config.get('block_aggregate', False)

        pipeline = ChatPipeline(config=run_config, query="")

        for i, item in enumerate(dataset[last_index-1:], start=last_index):
            query = item['query']
            ref_answer = item.get('answer_text', "")
            logging.info(f"[{task_name}] 评测 [{i}/{len(dataset)}]: {query[:30]}...")

            try:
                pipeline.query = query
                contexts, answer = pipeline.run()
            except Exception as e:
                logging.error(f"Pipeline 运行失败: {e}")
                contexts, answer = [], f"错误: {str(e)}"

            judge_scores = self._call_judges(query, contexts, answer, ref_answer)

            entry = {
                "id": i,
                "query": query,
                "answer": answer,
                task_name: {
                    "response": answer,
                    "contexts": contexts,
                    **judge_scores
                }
            }
            results.append(entry)

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)

        logging.info(f"任务 {task_name} 完成，结果保存至: {output_file}")

    def _run_task_legacy(self, task_name: str, task_config: Dict[str, Any], last_index: int = 1):
        """
        运行单个任务
        :param task_name: 任务名称，如 'no_fix'
        :param task_config: 任务配置，包含 collection_name, block_aggregate
        :param last_index: 从第几条开始（用于断点续写）
        """
        logging.info(f"开始评测任务: {task_name}")
        
        # 加载测试数据集
        with open(self.test_file_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        # 确定输出文件路径
        output_file = os.path.join(self.output_dir, f"{self.output_filename_base}_{task_name}.json")
        
        # 加载已有结果（断点续写）
        results, last_index = self._load_existing_results(output_file, last_index, len(dataset))
        if last_index > len(dataset):
            return

        run_config = self.full_config.copy()
        run_config['retriever'] = self.full_config.get('retriever', {}).copy()
        run_config['retriever']['collection_name'] = task_config.get('collection_name')
        run_config['retriever']['block_aggregate'] = task_config.get('block_aggregate', False)
        pipeline = ChatPipeline(config=run_config, query="")
        
        # 遍历数据集
        for i, item in enumerate(dataset[last_index-1:], start=last_index):
            query = item['query']
            ref_answer = item.get('answer_text', "")
            
            logging.info(f"[{task_name}] 评测 [{i}/{len(dataset)}]: {query[:30]}...")
            
            # 动态修改 retriever 配置
            run_config = self.full_config.copy()
            run_config['retriever'] = self.full_config.get('retriever', {}).copy()
            run_config['retriever']['collection_name'] = task_config.get('collection_name')
            run_config['retriever']['block_aggregate'] = task_config.get('block_aggregate', False)
            
            # 初始化 Pipeline
            pipeline = ChatPipeline(config=run_config, query=query)
            
            try:
                # 获取回答和上下文（contexts 是文本列表，不包含 ID）
                contexts, answer = pipeline.run()
            except Exception as e:
                logging.error(f"Pipeline 运行失败: {e}")
                contexts, answer = [], f"错误: {str(e)}"
            
            # 调用裁判打分
            judge_scores = self._call_judges(query, contexts, answer, ref_answer)
            
            # 构建条目（不包含 rerank_id）
            entry = {
                "id": i,
                "query": query,
                "answer": answer,   # 可选字段，保留原始回答
                task_name: {
                    "response": answer,
                    "contexts": contexts,
                    **judge_scores
                }
            }
            results.append(entry)
            
            # 实时保存
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
        
        logging.info(f"任务 {task_name} 完成，结果保存至: {output_file}")
    
    def run_all_tasks(self, last_test_index_per_task: Optional[Dict[str, int]] = None):
        """
        运行所有配置在 test.task 下的任务
        :param last_test_index_per_task: 可选，每个任务的断点索引，例如 {"no_fix": 5, "baseline_dense": 1}
        """
        tasks = self.test_cfg.get("task", {})
        if not tasks:
            logging.warning("未找到任何任务配置 (test.task 为空)")
            return
        
        original_start = 1
        if last_test_index_per_task and "original" in last_test_index_per_task:
            original_start = last_test_index_per_task["original"]
        self.run_original(original_start)

        for task_name, task_cfg in tasks.items():
            last_index = 1
            if last_test_index_per_task and task_name in last_test_index_per_task:
                last_index = last_test_index_per_task[task_name]
            self.run_task(task_name, task_cfg, last_index)
