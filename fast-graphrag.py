import gzip
import json
import pickle
import os
from openai import OpenAI

from dotenv import load_dotenv
from fast_graphrag import GraphRAG, QueryParam

load_dotenv()
client = OpenAI()


# === CONFIGURATION ===

WORKING_DIR = "./greek_myth_graph"

DOMAIN = """
Analyse Greek mythology texts.
Identify gods, heroes, creatures, places, and mythological events.
Extract relationships such as parent_of, sibling_of, fought_in, rules_over, etc.
Focus on genealogies and interactions between mythological figures.
"""

EXAMPLE_QUERIES = [
    "Who are the children of Zeus?",
    "How is Hades related to Zeus?",
    "What events involve Achilles?",
    "Which gods are connected to the Trojan War?",
]

ENTITY_TYPES = ["God", "Hero", "Creature", "Place", "Event"]

QUERIES = [
    "How is Zeus related to Cronus?",
    "Which gods overthrew the Titans?",
    "Who is the ruler of Mount Olympus?",
    "What links Gaea to Zeus?",
    "Who participated in Titanomachia",
    "How is Zeus connected to the Trojan War?",
]

# LOAD THE PRE-BUILT GRAPH

def load_graphrag() -> GraphRAG:
    """Initialise fast-graphrag pointing at the existing working directory."""
    return GraphRAG(
        working_dir=WORKING_DIR,
        domain=DOMAIN,
        example_queries="\n".join(EXAMPLE_QUERIES),
        entity_types=ENTITY_TYPES,
    )


def build_entity_catalog(working_dir: str) -> dict:
    """
    Extract the entity catalog from fast-graphrag's internal igraph store
    and classify each node into CHARACTERS, PLACES, or EVENTS.
    """
    graph_path = os.path.join(working_dir, "graph_igraph_data.pklz")
    with gzip.open(graph_path, "rb") as f:
        ig = pickle.load(f)

    characters, places, events = set(), set(), set()

    for vertex in ig.vs:
        name = vertex["name"]
        entity_type = vertex["type"].upper()

        if entity_type in {"GOD", "HERO", "CREATURE", "DEMI-GOD"}:
            characters.add(name)
        elif entity_type == "PLACE":
            places.add(name)
        elif entity_type == "EVENT":
            events.add(name)

    return {
        "CHARACTERS": sorted(characters),
        "PLACES":     sorted(places),
        "EVENTS":     sorted(events),
    }


def save_entity_catalog(catalog: dict, path: str = "entity_catalog.json") -> None:
    """Persist the entity catalog to disk for use in the custom GraphRAG pipeline."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)
    print(f"Entity catalog saved to '{path}'")

# === EVALUATE ===
def ask_and_evaluate(grag, query, response):
    # 1. Get GraphRAG answer
    answer = response.response

    # 2. Extract simple context (top entities)
    context = "\n".join([
        f"{entity.name} ({entity.type})"
        for entity, _ in response.context.entities[:5]
    ])

    # 3. Evaluation prompt
    prompt = f"""
You are evaluating a GraphRAG answer.

Question:
{query}

Answer:
{answer}

Context:
{context}

Score the answer from 1-5 on:
- correctness
- relevance
- reasoning
- faithfulness

Return ONLY JSON:
{{
  "correctness": ...,
  "relevance": ...,
  "reasoning": ...,
  "faithfulness": ...,
  "overall": ...
}}
"""

    # 4. Call LLM evaluator
    eval_res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0
    )

    scores = json.loads(eval_res.choices[0].message.content)

    # 5. Print nicely
    print("\nScore:", scores)



# === QUERY ===

def run_queries(grag: GraphRAG, queries: list, top_k: int = 5) -> None:
    """
    Run each query against the fast-graphrag knowledge graph and print:
      - Top-k entities ranked by Personalised PageRank score
      - LLM-generated answer grounded in the graph context
    """
    for i, query in enumerate(queries, start=1):
        print(f"\n{'='*60}")
        print(f"QUERY {i}: {query}")
        print(f"{'='*60}")

        response = grag.query(query)

        print(f"\nTOP-{top_k} ENTITIES:")
        print(f"  {'Rank':<5} {'Entity':<30} {'Score'}")
        print(f"  {'-'*5} {'-'*30} {'-'*10}")
        for rank, (entity, score) in enumerate(response.context.entities[:top_k], 1):
            print(f"  {rank:<5} {entity.name:<30} {score:.8f}")

        print(f"\nANSWER:")
        print(response.response)
        ask_and_evaluate(grag, query, response)
        # print(response.context)

# === GRAPH STATS ===
def print_graph_stats(working_dir: str) -> None:
    """Print node and edge counts from the fast-graphrag internal graph."""
    graph_path = os.path.join(working_dir, "graph_igraph_data.pklz")
    with gzip.open(graph_path, "rb") as f:
        ig = pickle.load(f)

    print(f"\n{'='*60}")
    print("FAST-GRAPHRAG KNOWLEDGE GRAPH STATISTICS")
    print(f"{'='*60}")
    print(f"  Nodes (entities) : {ig.vcount()}")
    print(f"  Edges (relations): {ig.ecount()}")
    print(f"  Density          : {ig.ecount() / (ig.vcount() * (ig.vcount()-1)):.4f}")

    # Node type breakdown
    from collections import Counter
    type_counts = Counter(v["type"] for v in ig.vs)
    print(f"\n  Node types:")
    for t, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"    {t:<15} {count}")
    print(f"{'='*60}")

# =============================================================================
# 4. MAIN
# =============================================================================

if __name__ == "__main__":
    print("Loading fast-graphrag knowledge graph ...")
    # grag = load_graphrag()
    print_graph_stats(WORKING_DIR)

    ## Uncomment to insert text and build the graph for the first time:
    # with open("Greek_Myth.txt", encoding="utf-8") as f:
    #     grag.insert(f.read())

    ## Uncomment to regenerate and save the entity catalog:
    # catalog = build_entity_catalog(WORKING_DIR)
    # save_entity_catalog(catalog)

    # run_queries(grag, QUERIES, top_k=5)