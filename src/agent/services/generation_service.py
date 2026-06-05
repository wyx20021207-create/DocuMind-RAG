import logging
from typing import Any, Dict

from src.rag.generator import Generator


class GenerationService:
    """Generation logic used by terminal graph nodes."""

    def __init__(self, generator_config: dict, fallback_message: str):
        self.generator = Generator(generator_config)
        self.fallback_message = fallback_message

    def generate(self, state: dict) -> Dict[str, Any]:
        question = state.get("question", "")
        documents = state.get("documents", [])
        internal_draft = state.get("internal_draft", "")
        generation_source = state.get("generation_source", "rag")

        if generation_source in ("fast_track", "self_refined") and internal_draft:
            logging.info(f"Generate node uses {generation_source} draft")
            return {"answer": internal_draft}

        logging.info(f"Generate node uses RAG with {len(documents)} documents")
        try:
            answer = self.generator.generate(query=question, contexts=documents or None)
            return {"answer": answer}
        except Exception as exc:
            logging.error(f"Generation failed: {exc}")
            return {"answer": f"生成答案时出错: {str(exc)}", "error": str(exc)}

    def chat(self, state: dict) -> Dict[str, Any]:
        question = state.get("question", "")
        try:
            answer = self.generator.generate(query=question, contexts=None)
            return {"answer": answer}
        except Exception as exc:
            return {"answer": f"生成回答时出错: {str(exc)}", "error": str(exc)}

    def fallback(self, state: dict) -> Dict[str, Any]:
        return {"answer": self.fallback_message, "route": "Fallback"}
