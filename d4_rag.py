
import re
import csv
from pathlib import Path

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm


POLICY_DIR = Path("data/policies")
EVAL_FILE = Path("data/raw/policy_eval.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

REJECTION_THRESHOLD = None


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks using the assignment's exact positions."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def get_embedding_function():
    """Use Sentence Transformers, falling back to Chroma's ONNX MiniLM model if needed."""
    try:
        function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        function(["embedding test"])
        print("EMBEDDING MODEL: SentenceTransformer all-MiniLM-L6-v2")
        return function, "SentenceTransformer all-MiniLM-L6-v2"
    except Exception as exc:
        print("SentenceTransformer unavailable:", str(exc)[:200])
        function = embedding_functions.ONNXMiniLM_L6_V2()
        function(["embedding test"])
        print("EMBEDDING MODEL: ONNXMiniLM_L6_V2")
        return function, "ONNXMiniLM_L6_V2"


def build_collection(size=400, overlap=60, embedding_function=None):
    """Build an in-memory cosine-similarity ChromaDB collection from policy chunks."""
    client = chromadb.Client()

    collection = client.create_collection(
        name=f"policy_{size}_{overlap}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    ids = []
    documents = []
    metadatas = []
    counts = {}

    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        chunks = chunk_text(text, size, overlap)
        counts[path.name] = len(chunks)

        for index, chunk in enumerate(chunks):
            ids.append(f"{path.stem}_{index}")
            documents.append(chunk)
            metadatas.append({
                "source": path.name,
                "chunk": index
            })

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    print(f"\nCHUNK SIZE: {size}, OVERLAP: {overlap}")
    print("CHUNKS PER POLICY:", counts)
    print("TOTAL CHUNKS:", collection.count())

    return client, collection, counts


def retrieve(query, k=3, collection=None):
    """Retrieve the top k policy chunks and convert cosine distance to similarity."""
    if collection is None:
        raise ValueError("A ChromaDB collection is required.")

    result = collection.query(
        query_texts=[query],
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    found = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        found.append({
            "source": metadata["source"],
            "similarity": 1 - float(distance),
            "text": document
        })

    return found


def keyword_baseline(question, policy_texts):
    """Rank policy files by shared non-stop words, breaking ties alphabetically."""
    words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP

    scores = {}

    for filename, text in policy_texts.items():
        file_words = set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP
        scores[filename] = len(words & file_words)

    return sorted(scores, key=lambda name: (-scores[name], name))[0]


def answer(question, collection=None, threshold=None):
    """Answer a policy question using only retrieved context above the threshold."""
    if threshold is None:
        threshold = REJECTION_THRESHOLD

    results = retrieve(question, 3, collection)

    if not results or results[0]["similarity"] < threshold:
        return "I don't have enough information to answer that.", []

    context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in results
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the context below. "
                "If the context does not support the answer, say you do not "
                "have enough information."
            )
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
        }
    ]

    response = call_llm(messages, temperature=0.0, max_tokens=300)

    return response, [item["source"] for item in results]


def ungrounded_answer(question):
    """Ask the mock assistant without retrieved policy context for comparison."""
    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_llm(messages, temperature=0.0, max_tokens=300)


def main():
    """Build the policy index, evaluate retrieval, test grounding and compare chunk sizes."""
    global REJECTION_THRESHOLD

    if not POLICY_DIR.exists() or not EVAL_FILE.exists():
        raise FileNotFoundError("Policy files or policy_eval.csv are missing.")

    policy_texts = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(POLICY_DIR.glob("*.txt"))
    }

    if len(policy_texts) != 5:
        raise ValueError(f"Expected 5 policy files, found {len(policy_texts)}.")

    questions = pd.read_csv(EVAL_FILE)
    questions["expected_file"] = questions["expected_file"].fillna("")
    questions["expected_fact"] = questions["expected_fact"].fillna("")

    if len(questions) != 16:
        raise ValueError(f"Expected 16 evaluation questions, found {len(questions)}.")

    embedding_function, embedding_name = get_embedding_function()

    mock_llm.reset()

    # Main collection: 400-character chunks with 60-character overlap.
    client, collection, counts = build_collection(
        400, 60, embedding_function
    )

    rows = []
    answerable_similarities = []
    unanswerable_similarities = []
    baseline_correct = 0

    print("\n--- RETRIEVAL EVALUATION ---")

    for _, item in questions.iterrows():
        question = item["question"]
        expected_file = item["expected_file"]
        expected_fact = item["expected_fact"]

        results = retrieve(question, 3, collection)

        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]
        hit_at_3 = (
            expected_file in [result["source"] for result in results]
            if expected_file else None
        )

        if expected_file:
            answerable_similarities.append(top1_similarity)

            if hit_at_3:
                pass

            if top1_source == expected_file:
                baseline_correct += (
                    keyword_baseline(question, policy_texts) == expected_file
                )
        else:
            unanswerable_similarities.append(top1_similarity)

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 4),
            "hit_at_3": hit_at_3,
            "grounded_answer": "",
            "ungrounded_answer": ""
        })

    lowest_answerable = min(answerable_similarities)
    highest_unanswerable = max(unanswerable_similarities)

    REJECTION_THRESHOLD = (
        lowest_answerable + highest_unanswerable
    ) / 2

    print("Answerable top-1 similarity range:",
          round(lowest_answerable, 3), "to",
          round(max(answerable_similarities), 3))

    print("Unanswerable top-1 similarity range:",
          round(min(unanswerable_similarities), 3), "to",
          round(highest_unanswerable, 3))

    print("Rejection threshold:", round(REJECTION_THRESHOLD, 3))
    print("Similarity gap:",
          round(lowest_answerable - highest_unanswerable, 3))

    # Grounded and ungrounded answers.
    grounded_correct = 0
    fallback_correct = 0
    top3_correct = 0
    closest_question = None
    closest_similarity = -float("inf")

    print("\n--- GROUNDED ANSWER EVALUATION ---")

    for index, item in questions.iterrows():
        question = item["question"]
        expected_file = item["expected_file"]
        expected_fact = item["expected_fact"]

        grounded, sources = answer(
            question, collection, REJECTION_THRESHOLD
        )

        ungrounded = ungrounded_answer(question)

        rows[index]["grounded_answer"] = grounded
        rows[index]["ungrounded_answer"] = ungrounded

        if expected_file:
            results = retrieve(question, 3, collection)
            retrieved_text = " ".join(x["text"] for x in results)

            if expected_file in [x["source"] for x in results]:
                top3_correct += 1

            if expected_fact.lower() in grounded.lower():
                grounded_correct += 1

        elif grounded == "I don't have enough information to answer that.":
            fallback_correct += 1

        if not expected_file and results_if_unanswerable(
            question, collection
        ) > closest_similarity:
            closest_similarity = results_if_unanswerable(
                question, collection
            )
            closest_question = question

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "rag_eval.csv", index=False
    )

    answerable = questions[questions["expected_file"] != ""]
    unanswerable = questions[questions["expected_file"] == ""]

    keyword_correct = sum(
        keyword_baseline(row["question"], policy_texts) == row["expected_file"]
        for _, row in answerable.iterrows()
    )

    print("Top-3 correct policy files:", top3_correct, "/", len(answerable))
    print("Top-1 correct policy files:", sum(
        row["top1_source"] == row["expected_file"]
        for row in rows if row["expected_file"]
    ), "/", len(answerable))
    print("Keyword baseline top-1:", keyword_correct, "/", len(answerable))
    print("Grounded answers with expected fact:",
          grounded_correct, "/", len(answerable))
    print("Unanswerable questions with exact fallback:",
          fallback_correct, "/", len(unanswerable))
    print("Closest unanswerable question:", closest_question)

    # Smaller chunk comparison: 200 characters with 30 overlap.
    print("\n--- SMALL CHUNK COMPARISON ---")

    small_client, small_collection, small_counts = build_collection(
        200, 30, embedding_function
    )

    small_top3 = 0
    small_grounded = 0

    for _, item in answerable.iterrows():
        question = item["question"]
        expected_file = item["expected_file"]
        expected_fact = item["expected_fact"]

        results = retrieve(question, 3, small_collection)
        retrieved_text = " ".join(x["text"] for x in results)

        if expected_fact.lower() in retrieved_text.lower():
            small_top3 += 1

        small_answer, _ = answer(
            question, small_collection, REJECTION_THRESHOLD
        )

        if expected_fact.lower() in small_answer.lower():
            small_grounded += 1

    print("Small chunk total:", small_collection.count())
    print("Expected facts in top 3 chunks:", small_top3, "/", len(answerable))
    print("Grounded answers with expected fact:",
          small_grounded, "/", len(answerable))

    print("\nEMBEDDING USED:", embedding_name)
    print("OUTPUT SAVED: outputs/rag_eval.csv")


def results_if_unanswerable(question, collection):
    """Return the top-1 similarity for an evaluation question."""
    return retrieve(question, 1, collection)[0]["similarity"]


if __name__ == "__main__":
    main()
