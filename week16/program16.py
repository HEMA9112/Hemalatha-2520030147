
import chromadb
import numpy as np

from pymongo import MongoClient
from sentence_transformers import SentenceTransformer


# ---------------- CONFIGURATION ----------------

MONGO_URI = "mongodb://localhost:27017"

CHUNK_SIZES = [20, 40, 80]

K_VALUES = [1, 3, 5]


# ---------------- SAMPLE QUESTIONS ----------------

QUERIES = [

    (
        "Who created Python?",
        "python",
        "Guido van Rossum"
    ),

    (
        "When was Python first released?",
        "python",
        "1991"
    ),

    (
        "How does MongoDB scale horizontally?",
        "mongodb",
        "sharding"
    ),

    (
        "What gives MongoDB high availability?",
        "mongodb",
        "automatic failover"
    ),

    (
        "Which index does Chroma use for search?",
        "chroma",
        "HNSW index"
    ),

    (
        "What does the parameter M control in HNSW?",
        "hnsw",
        "links per node"
    ),

    (
        "What is the effect of a larger ef search?",
        "hnsw",
        "improves recall"
    ),

    (
        "How does RAG reduce hallucination?",
        "rag",
        "reduces hallucination"
    ),

    (
        "How does byte pair encoding work?",
        "token",
        "frequent symbol pairs"
    ),

    (
        "When was the transformer introduced?",
        "attention",
        "2017"
    ),

    (
        "What does self attention do?",
        "attention",
        "every other token"
    ),

    (
        "What is mean reciprocal rank?",
        "metrics",
        "inverse rank"
    )

]


# ---------------- BUILD CHROMA COLLECTION ----------------

def build_collection(client, name, ids, vectors, metadatas=None):

    existing = [
        c.name for c in client.list_collections()
    ]

    if name in existing:
        client.delete_collection(name)

    collection = client.create_collection(
        name=name,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        embedding_function=None
    )

    for i in range(0, len(ids), 5000):

        collection.add(
            ids=ids[i:i + 5000],

            embeddings=vectors[i:i + 5000].tolist(),

            metadatas=(
                metadatas[i:i + 5000]
                if metadatas else None
            )
        )

    return collection


# ---------------- EVALUATION FUNCTION ----------------

def evaluate(db, client, model):

    # Generate question embeddings
    questions = [
        q for q, _, _ in QUERIES
    ]

    q_vecs = model.encode(
        questions,
        normalize_embeddings=True
    )

    results = []

    print("\nRETRIEVAL EVALUATION RESULTS")

    print(
        f"{'Size':>5} "
        f"{'K':>3} "
        f"{'HitRate@k':>10} "
        f"{'MRR@k':>7}"
    )

    # Test different chunk sizes
    for size in CHUNK_SIZES:

        rows = list(
            db.chunks.find({
                "chunk_size": size
            })
        )

        if not rows:
            print(
                f"No chunks found for size {size}"
            )
            continue

        # Map chunk IDs to their documents
        texts = {
            r["_id"]: r
            for r in rows
        }

        # Generate chunk embeddings
        vecs = model.encode(
            [r["text"] for r in rows],
            normalize_embeddings=True
        )

        # Create Chroma collection
        collection = build_collection(
            client,
            f"chunks_{size}",
            [r["_id"] for r in rows],
            np.asarray(vecs),
            [
                {"doc_id": r["doc_id"]}
                for r in rows
            ]
        )

        # Retrieve top 5 results
        found = collection.query(
            query_embeddings=np.asarray(
                q_vecs
            ).tolist(),

            n_results=min(
                max(K_VALUES),
                len(rows)
            )
        )["ids"]

        ranks = []

        # Find the rank of the first relevant chunk
        for (_, doc_id, phrase), ids in zip(
            QUERIES,
            found
        ):

            rank = next(

                (
                    pos
                    for pos, chunk_id in enumerate(
                        ids, 1
                    )

                    if (
                        texts[chunk_id]["doc_id"] == doc_id

                        and phrase.lower()
                        in texts[chunk_id]["text"].lower()
                    )
                ),

                None
            )

            ranks.append(rank)

        # Calculate Hit Rate and MRR
        for k in K_VALUES:

            hit_rate = sum(
                r is not None and r <= k
                for r in ranks
            ) / len(ranks)

            mrr = sum(
                1 / r
                for r in ranks
                if r is not None and r <= k
            ) / len(ranks)

            results.append(
                (hit_rate, mrr, size, k)
            )

            print(
                f"{size:>5} "
                f"{k:>3} "
                f"{hit_rate:>10.3f} "
                f"{mrr:>7.3f}"
            )

    # Select the best configuration
    if not results:
        print("\nNo evaluation results available.")
        return

    best = max(
        results,

        key=lambda r: (
            r[0],
            r[1],
            -r[2] * r[3]
        )
    )

    hit, mrr, size, k = best

    print("\nBEST CONFIGURATION")

    print("Best chunk size:", size)

    print("Best k:", k)

    print(f"Hit Rate: {hit:.3f}")

    print(f"MRR: {mrr:.3f}")


# ---------------- MAIN FUNCTION ----------------

def main():

    print(
        "PROGRAM 16: RETRIEVAL EVALUATION"
    )

    # Connect to MongoDB
    mongo = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=3000
    )

    mongo.admin.command("ping")

    db = mongo["rag_lab"]

    # Create persistent ChromaDB storage
    chroma = chromadb.PersistentClient(
        path="chroma_store"
    )

    # Load sentence transformer model
    print("\nLoading Sentence Transformer model...")

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    print("Model loaded successfully!")

    # Run evaluation
    evaluate(db, chroma, model)

    mongo.close()

    print("\nProgram 16 completed successfully!")


if __name__ == "__main__":
    main()
