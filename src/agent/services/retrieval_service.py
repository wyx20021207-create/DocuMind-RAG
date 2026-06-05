import logging
from typing import Any, Dict, List, Tuple

from src.rag.retriever import BlockAggregator, Reranker


class RetrievalService:
    """Retrieval logic used by agent graph nodes."""

    def __init__(self, retriever_config: dict, pre_retrieve_threshold: float = 0.9):
        self.block_aggregator = BlockAggregator(retriever_config)
        self.secondary_reranker = Reranker(retriever_config)
        self.relevance_threshold = retriever_config.get("relevance_threshold", 0.3)
        self.pre_retrieve_threshold = pre_retrieve_threshold

    def pre_retrieve(self, state: dict) -> Dict[str, Any]:
        question = state.get("question", "")
        logging.info(f"PreRetrieve quick check: {question[:50]}...")

        try:
            nodes = self.block_aggregator.base_retriever.retrieve(question)
            if not nodes:
                logging.warning("PreRetrieve returned no results")
                return {
                    "pre_retrieve_decision": "agent",
                    "pre_retrieve_score": 0.0,
                    "logic_path": f"{state.get('logic_path', '')} > PreRetrieve(no_results -> agent)",
                }

            texts = [node.get_content() for node in nodes]
            top_texts, top_scores = self.secondary_reranker.rerank_texts_with_scores(
                query=question,
                texts=texts,
                top_n=3,
            )

            if not top_scores:
                return {
                    "pre_retrieve_decision": "agent",
                    "pre_retrieve_score": 0.0,
                    "logic_path": f"{state.get('logic_path', '')} > PreRetrieve(no_scores -> agent)",
                }

            top_score = max(top_scores)
            logging.info(
                f"PreRetrieve top score: {top_score:.4f}, "
                f"threshold: {self.pre_retrieve_threshold}"
            )

            if top_score > self.pre_retrieve_threshold:
                logging.info(f"PreRetrieve direct RAG: {top_score:.4f}")
                return {
                    "documents": top_texts,
                    "rerank_scores": top_scores,
                    "is_relevant": True,
                    "pre_retrieve_decision": "direct_rag",
                    "pre_retrieve_score": top_score,
                    "generation_source": "pre_retrieve_rag",
                    "loop_count": 0,
                    "logic_path": f"{state.get('logic_path', '')} > PreRetrieve({top_score:.4f} -> direct_RAG)",
                }

            logging.info(f"PreRetrieve continues agent flow: {top_score:.4f}")
            return {
                "pre_retrieve_decision": "agent",
                "pre_retrieve_score": top_score,
                "logic_path": f"{state.get('logic_path', '')} > PreRetrieve({top_score:.4f} -> agent)",
            }
        except Exception as exc:
            logging.error(f"PreRetrieve failed: {exc}")
            return {
                "pre_retrieve_decision": "agent",
                "pre_retrieve_score": 0.0,
                "logic_path": f"{state.get('logic_path', '')} > PreRetrieve(error -> agent)",
            }

    def retrieve(self, state: dict) -> Dict[str, Any]:
        question = state.get("question", "")
        strategy = state.get("strategy", "multi")
        keyword_groups: List[str] = state.get("keyword_groups", [question])
        loop_count = state.get("loop_count", 0)

        logging.info(
            f"Retrieve node: strategy={strategy}, keyword_groups={len(keyword_groups)}"
        )

        if strategy == "single":
            documents, all_scores = self._single_recall(question, keyword_groups)
        else:
            documents, all_scores = self._multi_recall(question, keyword_groups)

        top_score = max(all_scores) if all_scores else 0.0
        is_relevant = top_score >= self.relevance_threshold

        logging.info(
            f"Retrieve done: {len(documents)} documents, "
            f"top rerank score={top_score:.4f}, "
            f"threshold={self.relevance_threshold}, "
            f"relevant={is_relevant}"
        )

        return {
            "documents": documents,
            "rerank_scores": all_scores,
            "is_relevant": is_relevant,
            "loop_count": loop_count + 1 if not is_relevant else loop_count,
        }

    def _multi_recall(
        self, question: str, keyword_groups: List[str]
    ) -> Tuple[List[str], List[float]]:
        primary_list = []
        secondary_pool = []
        all_scores = []

        for index, keyword in enumerate(keyword_groups):
            try:
                nodes = self.block_aggregator.base_retriever.retrieve(keyword)
                if not nodes:
                    continue

                _, top_texts = self.block_aggregator.reranker.rerank(keyword, nodes)
                if not top_texts:
                    continue

                primary_list.append(top_texts[0])
                if len(top_texts) > 1:
                    secondary_pool.extend(top_texts[1:])
            except Exception as exc:
                logging.error(f"Keyword group {index + 1} retrieval failed: {exc}")
                continue

        if secondary_pool:
            try:
                second_results, second_scores = self.secondary_reranker.rerank_texts_with_scores(
                    query=question,
                    texts=secondary_pool,
                    top_n=1,
                )
                if second_results:
                    primary_list.append(second_results[0])
                    all_scores.extend(second_scores)
            except Exception as exc:
                logging.error(f"Secondary rerank failed: {exc}")

        result = primary_list[:5]
        return result, all_scores if all_scores else [self.relevance_threshold]

    def _single_recall(
        self, question: str, keyword_groups: List[str]
    ) -> Tuple[List[str], List[float]]:
        query = keyword_groups[0] if keyword_groups else question

        try:
            nodes = self.block_aggregator.base_retriever.retrieve(query)
            if not nodes:
                return [query], [0.0]

            rerank_ids, rerank_texts = self.block_aggregator.reranker.rerank(
                query, nodes
            )
            _, rerank_scores = self.secondary_reranker.rerank_texts_with_scores(
                query=query,
                texts=rerank_texts,
                top_n=3,
            )

            if not rerank_texts:
                return [query], [0.0]

            expanded = self._context_aware_expand(rerank_ids, rerank_texts, query)
            result = expanded + rerank_texts[1:3]
            return result[:5], rerank_scores

        except Exception as exc:
            logging.error(f"Single recall failed: {exc}")
            return [query], [0.0]

    def _context_aware_expand(
        self, rerank_ids: List[str], rerank_texts: List[str], query: str
    ) -> List[str]:
        if not rerank_ids or not rerank_texts:
            return []

        top_text = rerank_texts[0]
        chunk_type = self._detect_chunk_type(top_text)

        try:
            nodes = self.block_aggregator.base_retriever.retrieve(query)
            node_map = {node.node.node_id: node for node in nodes}
            node = node_map.get(rerank_ids[0])
            if node:
                chunk_id = node.metadata.get("id")
                if chunk_id is not None:
                    expanded = self._get_adjacent_chunks(int(chunk_id), chunk_type)
                    if expanded:
                        return [top_text] + expanded
        except Exception as exc:
            logging.warning(f"Context-aware expansion failed: {exc}")

        return [top_text]

    def _detect_chunk_type(self, text: str) -> str:
        for keyword, type_name in [
            ("证明", "proof"),
            ("定理", "theorem"),
            ("定义", "definition"),
            ("例题", "example"),
            ("命题", "proposition"),
            ("推论", "corollary"),
        ]:
            if keyword in text[:200]:
                return type_name
        return "other"

    def _get_adjacent_chunks(self, chunk_id: int, chunk_type: str) -> List[str]:
        try:
            q_client = self.block_aggregator.q_client
            collection = self.block_aggregator.collection_name

            if chunk_type in ("theorem", "definition", "proposition", "corollary"):
                texts = []
                for offset in range(1, 10):
                    hit = q_client.retrieve(
                        collection_name=collection,
                        ids=[chunk_id + offset],
                        with_payload=True,
                    )
                    if not hit:
                        break
                    text = hit[0].payload.get("text", "")
                    if any(
                        marker in text[:100]
                        for marker in ("**定理", "**定义", "**例题", "**推论", "**命题")
                    ):
                        break
                    texts.append(text)
                return texts

            if chunk_type == "proof":
                texts = []
                for offset in range(1, 10):
                    hit = q_client.retrieve(
                        collection_name=collection,
                        ids=[chunk_id - offset],
                        with_payload=True,
                    )
                    if not hit:
                        break
                    text = hit[0].payload.get("text", "")
                    if any(
                        marker in text[:100]
                        for marker in ("**证明", "**解", "**例题", "**定理", "**定义")
                    ):
                        break
                    texts.insert(0, text)
                return texts

            return []
        except Exception as exc:
            logging.warning(f"Adjacent chunk lookup failed: {exc}")
            return []
