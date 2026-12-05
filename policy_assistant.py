
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from llm_client import call_llm


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
POLICY_DIR = BASE_DIR / "data" / "policies"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3
MAX_DISTANCE = 0.68

FALLBACK = "I don't have enough information to answer that."

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]


# --------------------------------------------------
# Text chunking
# --------------------------------------------------

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split policy text into overlapping character chunks."""

    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)

        if start + size >= len(text):
            break

        start += size - overlap

    return chunks


# --------------------------------------------------
# Build the policy knowledge base
# --------------------------------------------------

def initialize_policy_assistant():
    """
    Load policy files, create embeddings, and build
    an in-memory ChromaDB collection.
    """

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    all_chunks = []

    for filename in POLICY_FILES:
        file_path = POLICY_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Policy file not found: {file_path}"
            )

        text = file_path.read_text(encoding="utf-8")
        file_chunks = chunk_text(text)

        for chunk_number, chunk in enumerate(file_chunks):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    "source": filename,
                    "chunk": chunk_number
                }
            })

    print(f"Loaded {len(POLICY_FILES)} policy files.")
    print(f"Created {len(all_chunks)} chunks.")

    client = chromadb.Client()

    collection = client.create_collection(
        name="tataplay_policies",
        metadata={"hnsw:space": "cosine"}
    )

    documents = [item["text"] for item in all_chunks]
    metadatas = [item["metadata"] for item in all_chunks]
    ids = [
        f"policy_chunk_{i}"
        for i in range(len(all_chunks))
    ]

    print("Generating embeddings...")

    embeddings = model.encode(
        documents,
        normalize_embeddings=True
    ).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print("Policy knowledge base initialized.")

    return model, client, collection


# --------------------------------------------------
# Retrieve relevant policy chunks
# --------------------------------------------------

def retrieve_policy(question, model, collection, top_k=TOP_K):
    """Retrieve the most relevant policy chunks."""

    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for i in range(len(results["documents"][0])):
        retrieved.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "distance": results["distances"][0][i]
        })

    return retrieved


# --------------------------------------------------
# Generate a grounded policy answer
# --------------------------------------------------

def answer_policy_question(
    question,
    model,
    collection,
    top_k=TOP_K,
    max_distance=MAX_DISTANCE
):
    """
    Retrieve policy context and generate an answer.
    Reject low-relevance retrievals using the
    evaluation-calibrated distance threshold.
    """

    retrieved = retrieve_policy(
        question,
        model,
        collection,
        top_k=top_k
    )

    top1_distance = (
        retrieved[0]["distance"]
        if retrieved else None
    )

    # Answerability gate
    if not retrieved or top1_distance > max_distance:
        return {
            "question": question,
            "answer": FALLBACK,
            "sources": [],
            "top1_distance": top1_distance,
            "status": "unanswerable"
        }

    context_parts = []

    for item in retrieved:
        context_parts.append(
            f"[{item['source']}]\n{item['text']}"
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": """
You are the TATA PLAY POLICY ASSISTANT.

Answer the user's question using only the supplied
policy context.

Rules:
- Use only facts explicitly supported by the context.
- Never invent policy rules, amounts, fees, or timelines.
- If the context does not contain enough information,
  respond exactly:
  I don't have enough information to answer that.
- Keep the answer concise.
"""
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    answer = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    return {
        "question": question,
        "answer": answer,
        "sources": list(dict.fromkeys(
            item["source"] for item in retrieved
        )),
        "top1_distance": top1_distance,
        "status": "answered"
    }
