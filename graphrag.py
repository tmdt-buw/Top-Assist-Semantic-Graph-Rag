from typing import List, Dict, Any, Optional
import numpy as np
import concurrent.futures
import traceback

from SPARQLWrapper import SPARQLWrapper, JSON

from langchain_chroma import Chroma
import chromadb

from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# ----------------- Helper utilities -----------------
def normalize(vec: np.ndarray):
    v = np.array(vec, dtype=float)
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    a_n = normalize(a)
    b_n = normalize(b)
    return float(np.dot(a_n, b_n))

def invoke_with_timeout(chain, messages, timeout_seconds=500):
    """
    Run chain.invoke(messages) in a worker thread and return result.
    On timeout, try to cancel and return None _without blocking_.
    NOTE: this does NOT forcibly kill the running call (threads can't be killed),
    but it ensures your main thread does not wait for it and continues.
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_invoke_safe, chain, messages)

    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError:
        # best-effort cancel and return None immediately
        try:
            future.cancel()
        except Exception:
            pass
        # shutdown with wait=False to avoid waiting for the worker to finish
        try:
            executor.shutdown(wait=False)
        except Exception:
            pass

        print(f"Timeout after {timeout_seconds}s → skipping task.")
        return None
    except Exception:
        # if the worker raised, propagate/log the traceback and return None
        traceback.print_exc()
        try:
            executor.shutdown(wait=False)
        except Exception:
            pass
        return None
    finally:
        # ensure we release resources if future finished quickly
        if not executor._shutdown:
            try:
                executor.shutdown(wait=False)
            except Exception:
                pass


def _invoke_safe(chain, messages):
    """Helper that calls chain.invoke and catches exceptions (so they can be re-raised in the main thread)."""
    try:
        return chain.invoke(messages)
    except Exception as e:
        # Re-raise so the calling thread sees the exception in future.result()
        raise



# ----------------- Hybrid RDF/SPARQL Graph Retriever (GraphDB / RDFLib-compatible) -----------------
class GraphRetrieverHybrid:
    """
    SPARQL-based GraphRetrieverHybrid.
    - Uses Chroma for seeds (taskId literals)
    - Uses SPARQLWrapper to query a GraphDB/SPARQL endpoint
    - Performs batched 1-hop and 2-hop expansions (both directions)
    - Avoids cycles (no repeated nodes in a path)
    - Returns candidates that have a taskId literal
    """

    # Default namespace based on the TTL
    NS = "http://example.org/schema#"

    def __init__(
        self,
        sparql_endpoint: str,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_collection: str = "exercises",
        embedding_function=None,
        seed_k: int = 30,
        max_nodes_per_seed: int = 100,
    ):
        # SPARQL endpoint (GraphDB) client
        self.sparql = SPARQLWrapper(sparql_endpoint)
        self.sparql.setReturnFormat(JSON)

        # Chroma setup (unchanged)
        chromaclient = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        self.chroma = Chroma(
            client=chromaclient,
            collection_name=chroma_collection,
            embedding_function=embedding_function,
        )

        # embedding function object (must support embed_query and embed_documents)
        self.embedding = embedding_function

        # seeds
        self.seed_k = seed_k

        # limits
        self.max_nodes_per_seed = max_nodes_per_seed

        # predicates to probe for text & simplified nodes (try multiple names to be robust)
        self.task_id_pred = f"<{self.NS}taskId>"
        self.task_text_preds = [f"<{self.NS}taskText>", f"<{self.NS}text>", f"<{self.NS}taskDescription>"]
        self.has_simplified_pred = f"<{self.NS}hasSimplifiedVersion>"
        # simplified text predicate possibilities
        self.simpl_text_preds = [f"<{self.NS}taskText>", f"<{self.NS}text>", f"<{self.NS}simplifiedText>"]

    def close(self):
        # nothing to close for SPARQLWrapper/chroma http client explicitly
        try:
            pass
        except Exception:
            pass

    # ----------------- Step A: seed retrieval from Chroma -----------------
    def _retrieve_seeds_from_chroma(self, query_text: str, k: Optional[int] = None):
        k = k or self.seed_k
        docs_and_scores = self.chroma.similarity_search_with_score(query_text, k=k)
        seeds = []
        for doc, score in docs_and_scores:
            task_id = None
            if hasattr(doc, "metadata") and isinstance(doc.metadata, dict):
                task_id = doc.metadata.get("task_id") or doc.metadata.get("id")
            if not task_id and hasattr(doc, "id"):
                task_id = doc.id
            seeds.append({"task_id_short": task_id, "seed_score": float(score), "doc": doc})
        seeds = [s for s in seeds if s["task_id_short"]]
        print(f"Chroma found: {len(seeds)}")
        return seeds

    # ----------------- SPARQL helpers -----------------
    def _sparql_values_literal_block(self, var: str, values: List[str]) -> str:
        if not values:
            return ""
        escaped = []
        for v in values:
            # Escape quotes inside
            v_esc = v.replace('"', '\\"')
            escaped.append(f'"{v_esc}"')
        return f"VALUES ?{var} {{ {' '.join(escaped)} }}\n"

    def _run_sparql(self, query: str) -> List[Dict[str, Any]]:
        self.sparql.setQuery(query)
        try:
            res = self.sparql.query().convert()
            return res.get("results", {}).get("bindings", [])
        except Exception as e:
            print("SPARQL query error:", e)
            return []

    # ----------------- Step B: SPARQL expansions -----------------
    def _find_seed_tasks(self, seed_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Find task URIs that match the given seed literal taskIds.
        Returns list of dicts: { task_uri, task_id_literal, original_text (optional), simplified_text (optional) }
        """
        if not seed_ids:
            return []

        values_block = self._sparql_values_literal_block("seedId", seed_ids)

        # Build OPTIONAL blocks to try multiple possible task text predicates
        text_optionals = "\n".join(
            f"OPTIONAL {{ ?task {pred} ?originalText . }}"
            for pred in self.task_text_preds
        )

        # try fetching simplified version text if present
        simpl_text_optionals = "\n".join(
            f"OPTIONAL {{ ?simp {pred} ?simplText . }}"
            for pred in self.simpl_text_preds
        )

        query = f"""
        PREFIX ex: <{self.NS}>
        SELECT DISTINCT ?task ?taskId ?originalText ?simp ?simplText WHERE {{
            {values_block}
            ?task {self.task_id_pred} ?taskId .
            FILTER(?taskId = ?seedId)
            {text_optionals}
            OPTIONAL {{
                ?task {self.has_simplified_pred} ?simp .
                {simpl_text_optionals}
            }}
        }}
        LIMIT {len(seed_ids) * self.max_nodes_per_seed}
        """

        rows = self._run_sparql(query)
        results = []
        for r in rows:
            task_uri = r.get("task", {}).get("value")
            task_id = r.get("taskId", {}).get("value")
            orig = r.get("originalText", {}).get("value") if r.get("originalText") else None
            simpl_text = r.get("simplText", {}).get("value") if r.get("simplText") else None
            results.append({
                "task_uri": task_uri,
                "task_id": task_id,
                "original_text": orig,
                "simplified_text": simpl_text
            })
        return results

    def _expand_1_hop(self, seed_task_uris: List[str]) -> List[Dict[str, Any]]:
        """
        For a list of task URIs, find all 1-hop neighbors (incoming + outgoing),
        and return nodes that have a taskId literal (i.e., are Tasks) and their texts.
        Returns list of candidate dicts similar to _find_seed_tasks.
        """
        if not seed_task_uris:
            return []

        # Build VALUES block for URIs
        values = " ".join(f"<{u}>" for u in seed_task_uris)
        values_block = f"VALUES ?seedTask {{ {values} }}"

        text_optionals = "\n".join(
            f"OPTIONAL {{ ?neighbor {pred} ?neighborText . }}"
            for pred in self.task_text_preds
        )
        simpl_text_optionals = "\n".join(
            f"OPTIONAL {{ ?simp {pred} ?simplText . }}"
            for pred in self.simpl_text_preds
        )

        query = f"""
        PREFIX ex: <{self.NS}>
        SELECT DISTINCT ?neighbor ?neighborId ?neighborText ?simp ?simplText WHERE {{
            {values_block}
            {{
                ?seedTask ?p ?neighbor .
            }} UNION {{
                ?neighbor ?p ?seedTask .
            }}
            OPTIONAL {{ ?neighbor {self.task_id_pred} ?neighborId . }}
            {text_optionals}
            OPTIONAL {{
                ?neighbor {self.has_simplified_pred} ?simp .
                {simpl_text_optionals}
            }}
            # only keep neighbors that have a taskId literal (i.e., are tasks)
            FILTER(bound(?neighborId))
        }}
        LIMIT {self.max_nodes_per_seed * len(seed_task_uris)}
        """

        rows = self._run_sparql(query)
        results = []
        for r in rows:
            uri = r.get("neighbor", {}).get("value")
            nid = r.get("neighborId", {}).get("value") if r.get("neighborId") else None
            ntext = r.get("neighborText", {}).get("value") if r.get("neighborText") else None
            simpl_text = r.get("simplText", {}).get("value") if r.get("simplText") else None
            if nid:
                results.append({
                    "task_uri": uri,
                    "task_id": nid,
                    "original_text": ntext,
                    "simplified_text": simpl_text,
                    "hops": 1
                })
        return results

    def _expand_2_hop(self, seed_task_uris: List[str]) -> List[Dict[str, Any]]:
        """
        2-hop expansion: seedTask -> n1 -> n2 (both directions allowed at each step),
        but ensure n2 != seedTask and n2 != n1 (cycle avoidance).
        Returns list of candidate dicts for nodes that have a taskId literal.
        """
        if not seed_task_uris:
            return []

        values = " ".join(f"<{u}>" for u in seed_task_uris)
        values_block = f"VALUES ?seedTask {{ {values} }}"

        text_optionals = "\n".join(
            f"OPTIONAL {{ ?n2 {pred} ?n2Text . }}"
            for pred in self.task_text_preds
        )
        simpl_text_optionals = "\n".join(
            f"OPTIONAL {{ ?simp {pred} ?simplText . }}"
            for pred in self.simpl_text_preds
        )

        # We allow any predicate on each hop; use variables ?n1 and ?n2
        query = f"""
        PREFIX ex: <{self.NS}>
        SELECT DISTINCT ?n2 ?n2Id ?n2Text ?simp ?simplText WHERE {{
            {values_block}
            # first hop (seedTask <-> n1)
            {{
                ?seedTask ?p1 ?n1 .
            }} UNION {{
                ?n1 ?p1 ?seedTask .
            }}
            # second hop (n1 <-> n2)
            {{
                ?n1 ?p2 ?n2 .
            }} UNION {{
                ?n2 ?p2 ?n1 .
            }}
            # avoid trivial cycles: n2 not equal to seedTask or n1
            FILTER(?n2 != ?seedTask && ?n2 != ?n1)
            OPTIONAL {{ ?n2 {self.task_id_pred} ?n2Id . }}
            {text_optionals}
            OPTIONAL {{
                ?n2 {self.has_simplified_pred} ?simp .
                {simpl_text_optionals}
            }}
            FILTER(bound(?n2Id))
        }}
        LIMIT {self.max_nodes_per_seed * len(seed_task_uris)}
        """

        rows = self._run_sparql(query)
        results = []
        for r in rows:
            uri = r.get("n2", {}).get("value")
            nid = r.get("n2Id", {}).get("value") if r.get("n2Id") else None
            ntext = r.get("n2Text", {}).get("value") if r.get("n2Text") else None
            simpl_text = r.get("simplText", {}).get("value") if r.get("simplText") else None
            if nid:
                results.append({
                    "task_uri": uri,
                    "task_id": nid,
                    "original_text": ntext,
                    "simplified_text": simpl_text,
                    "hops": 2
                })
        return results

    # ----------------- Full pipeline: get_examples -----------------
    def get_examples(self,
                     text: str,
                     hops: int = 2,
                     top_n_output: int = 10,
                     seed_k: Optional[int] = None,
                     top_seed_keep: int = 20) -> List[Dict[str, Any]]:
        """
        Pipeline (embedding similarity removed):
         - retrieve seeds from Chroma
         - resolve seed -> task URIs in RDF
         - expand 1-hop and 2-hop
         - collect candidates
         - compute and rank by propagation_score
        """

        # Step 0: retrieve seeds from Chroma
        seed_k = seed_k or self.seed_k
        seeds = self._retrieve_seeds_from_chroma(text, k=seed_k)
        if not seeds:
            return []

        # Build map short_id -> highest seed similarity
        seed_scores_map = {}
        for s in seeds:
            sid = s["task_id_short"]
            if not sid:
                continue
            seed_scores_map[sid] = max(seed_scores_map.get(sid, 0.0), s["seed_score"])

        # Sort seed ids and keep top_seed_keep
        sorted_seeds = sorted(seed_scores_map.items(), key=lambda kv: -kv[1])
        top_seed_keep = min(top_seed_keep, len(sorted_seeds))
        top_seeds = [sid for sid, score in sorted_seeds[:top_seed_keep]]
        if not top_seeds:
            return []

        # Step 1: resolve seed IDs to task URIs in RDF
        seed_task_rows = self._find_seed_tasks(top_seeds)
        seed_task_uris = [r["task_uri"] for r in seed_task_rows if r.get("task_uri")]

        # Step 2: expand 1-hop and 2-hop
        candidates_rows = []

        # include seed tasks as 0-hop candidates
        for r in seed_task_rows:
            candidates_rows.append({**r, "hops": 0})

        if hops >= 1:
            candidates_rows.extend(self._expand_1_hop(seed_task_uris))

        if hops >= 2:
            candidates_rows.extend(self._expand_2_hop(seed_task_uris))

        if not candidates_rows:
            return []

        # Step 3: aggregate by task_id and compute propagation_score ONLY
        candidate_map: Dict[str, Dict[str, Any]] = {}

        for row in candidates_rows:
            tid = row.get("task_id")
            if not tid:
                continue

            # compute propagation_score (best similarity from seed IDs contained in tid)
            propagation_score = 0.0

            for seed_short, ssim in seed_scores_map.items():
                if seed_short and seed_short in tid:
                    propagation_score = max(propagation_score, ssim)

            # fallback: use highest seed score if no id match
            if propagation_score == 0.0 and seed_scores_map:
                propagation_score = max(seed_scores_map.values())

            # create or update entry
            entry = {
                "task_id": tid,
                "original": row.get("original_text"),
                "simplified": row.get("simplified_text"),
                "propagation_score": propagation_score,
                "paths": [{"hops": int(row.get("hops", 0))}] if row.get("hops", 0) else []
            }

            existing = candidate_map.get(tid)
            if existing is None:
                candidate_map[tid] = entry
            else:
                # keep best propagation_score only
                if propagation_score > existing["propagation_score"]:
                    candidate_map[tid] = entry

        all_candidates = list(candidate_map.values())
        if not all_candidates:
            return []

        # Step 4: final ranking (ONLY propagation_score)
        for c in all_candidates:
            c["final_score"] = c["propagation_score"]

        all_candidates.sort(key=lambda x: -x["final_score"])

        print(f"""Seeds requested: {len(seeds)},
                    kept top seeds: {len(top_seeds)},
                    candidates after expand: {len(all_candidates)},
                    returned: {len(all_candidates[:top_n_output])}""")

        return all_candidates[:top_n_output]


# ----------------- Prompt builder (few-shot) -----------------
class HybridGraphPromptBuilder:
    """Builds few-shot-prompt with retrieved examples."""

    def __init__(self, retriever: GraphRetrieverHybrid, n_examples: int = 1):
        self.retriever = retriever
        self.n_examples = n_examples

    def create_prompt(self, text: str) -> str:
        examples = self.retriever.get_examples(text, hops=2, top_n_output=self.n_examples)

        print(f"Putting {len(examples)} examples in prompt.")

        examples_text = " // \n".join(
            f"Original: {ex.get('original')} --> Vereinfacht: {ex.get('simplified')}"
            for ex in examples
        )

        prompt = f"""Objective: Simplify a given question into 'Einfache Sprache' (Simple Language) to make it easier for
            students to understand, especially those with reading difficulties or for whom German is not their native
            language. The task should be clarified without changing its meaning or reducing the number of answer options.

            Simplification Guidelines:
            1. Headline: Start with a brief headline that summarizes the topic.
            2. Clear and Simple: Remove unnecessary filler words.
            3. Short Sentences: Use short, clear sentences.
            4. Simple Vocabulary: Avoid complicated or rare words and use simple, familiar terms. Retain technical terms only if they are necessary.
            5. Only answer in German!
            6. Only return the simplified text!

            Simplification Process:
            1. Understand the Task: Identify what the question is asking the students to do.
            2. Count Answer Options: Ensure that the simplified question includes the same number of answer options.
            3. Use Examples: Review any provided examples to assist in your simplification.
            4. Simplified Text: Rewrite the question in 'Einfache Sprache' without altering the original meaning or the number of answer options.

            Example Simplifications: {examples_text}
            """

        return prompt.strip()


# ----------------- translate_with_hybridgraph convenience function -----------------
def translate_with_hybridgraph(text: str, model, embeddings, timeout_seconds=500) -> str:
    retriever = GraphRetrieverHybrid(
        sparql_endpoint="http://localhost:7200/repositories/your_repo",  # change to your GraphDB endpoint
        chroma_host="localhost",
        chroma_port=8000,
        chroma_collection="exercises",
        embedding_function=embeddings,
    )

    builder = HybridGraphPromptBuilder(retriever, n_examples=10)
    prompt_template = RunnableLambda(builder.create_prompt)
    chain = prompt_template | model | StrOutputParser()

    try:
        output_text = invoke_with_timeout(chain, text, timeout_seconds=timeout_seconds)

        if output_text is None:
            print(f"Skipping task due to timeout.")
            return "Timeout"

        return output_text

    finally:
        try:
            retriever.close()
        except Exception:
            pass

