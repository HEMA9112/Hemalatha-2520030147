
import time
import chromadb
import numpy as np

# ---------------- CONFIGURATION ----------------

N = 20000
DIM = 128
N_QUERIES = 100
K = 10

EF_VALUES = [10, 50, 100, 200, 400]


# ---------------- STEP 1: NORMALIZE VECTORS ----------------

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---------------- STEP 2: BUILD CHROMA COLLECTION ----------------

def build_collection(client, name, ids, vectors, **hnsw):

    existing = [
        c.name for c in client.list_collections()
    ]

    if name in existing:
        client.delete_collection(name)

    collection = client.create_collection(
        name=name,
        configuration={
            "hnsw": {
                "space": "cosine",
                **hnsw
            }
        },
        embedding_function=None
    )

    for i in range(0, len(ids), 5000):

        collection.add(
            ids=ids[i:i + 5000],
            embeddings=vectors[i:i + 5000].tolist()
        )

    return collection


# ---------------- STEP 3: HNSW BENCHMARK ----------------

def hnsw_benchmark(client):

    print("\nGenerating synthetic vectors...")

    rng = np.random.default_rng(42)

    data = unit(
        rng.standard_normal(
            (N, DIM)
        ).astype(np.float32)
    )

    queries = unit(
        rng.standard_normal(
            (N_QUERIES, DIM)
        ).astype(np.float32)
    )

    ids = [str(i) for i in range(N)]

    # Exact nearest neighbours
    print("\nCalculating exact nearest neighbours...")

    start = time.perf_counter()

    exact = [
        set(np.argsort(-(data @ q))[:K])
        for q in queries
    ]

    exact_time = (
        time.perf_counter() - start
    ) * 1000 / N_QUERIES

    print(
        f"Exact search: {exact_time:.2f} ms/query"
    )

    print("\nHNSW BENCHMARK RESULTS")

    print(
        f"{'ef_search':>10} "
        f"{'Recall@10':>12} "
        f"{'Latency(ms)':>13}"
    )

    # Test different ef_search values
    for ef in EF_VALUES:

        collection = build_collection(
            client,
            f"bench_{ef}",
            ids,
            data,
            ef_search=ef,
            ef_construction=100,
            max_neighbors=16
        )

        # Warm-up query
        collection.query(
            query_embeddings=queries[:1].tolist(),
            n_results=K
        )

        hits = 0
        elapsed = 0.0

        for query, truth in zip(queries, exact):

            start = time.perf_counter()

            result = collection.query(
                query_embeddings=[
                    query.tolist()
                ],
                n_results=K,
                include=[]
            )

            elapsed += (
                time.perf_counter() - start
            )

            retrieved = {
                int(i) for i in result["ids"][0]
            }

            hits += len(truth & retrieved)

        recall = hits / (K * N_QUERIES)

        latency = (
            elapsed * 1000 / N_QUERIES
        )

        print(
            f"{ef:>10} "
            f"{recall:>12.3f} "
            f"{latency:>13.2f}"
        )

        # Remove temporary benchmark collection
        client.delete_collection(collection.name)


# ---------------- STEP 4: MAIN FUNCTION ----------------

def main():

    print("PROGRAM 15: CHROMA HNSW BENCHMARK")

    client = chromadb.PersistentClient(
        path="chroma_store"
    )

    hnsw_benchmark(client)

    print("\nHNSW benchmarking completed!")


if __name__ == "__main__":
    main()
