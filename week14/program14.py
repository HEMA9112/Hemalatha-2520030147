
import re
from datetime import datetime, timezone
from pathlib import Path
from pymongo import MongoClient

# ---------------- CONFIGURATION ----------------

MONGO_URI = "mongodb://localhost:27017"
DATA_DIR = Path("docs")

CHUNK_SIZES = [20, 40, 80]
OVERLAP_RATIO = 0.25


# ---------------- STEP 1: LOAD DOCUMENTS ----------------

def load_documents():

    DATA_DIR.mkdir(exist_ok=True)

    documents = []

    for file in sorted(DATA_DIR.glob("*.txt")):
        documents.append({
            "doc_id": file.stem,
            "source": str(file),
            "text": file.read_text(encoding="utf-8")
        })

    return documents


# ---------------- STEP 2: CLEAN TEXT ----------------

def clean(text):

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ---------------- STEP 3: CHUNK DOCUMENTS ----------------

def chunk(text, size, overlap):

    words = text.split()
    step = size - overlap

    chunks = []

    for start in range(0, len(words), step):

        piece = words[start:start + size]

        if not piece:
            break

        chunks.append(" ".join(piece))

        if start + size >= len(words):
            break

    return chunks


# ---------------- STEP 4: INGEST INTO MONGODB ----------------

def ingest(db):

    # Clear old collections for a fresh experiment
    db.documents.drop()
    db.chunks.drop()

    documents = load_documents()

    print("\nDocuments loaded:", len(documents))

    for document in documents:

        document["text"] = clean(document["text"])

        document["metadata"] = {
            "source": document["source"],
            "word_count": len(document["text"].split()),
            "ingested_at": datetime.now(timezone.utc)
        }

        db.documents.insert_one(document)

        print("Stored document:", document["doc_id"])

    # Create chunks for each configured size
    for size in CHUNK_SIZES:

        overlap = int(size * OVERLAP_RATIO)

        for document in db.documents.find():

            pieces = chunk(
                document["text"],
                size,
                overlap
            )

            for i, piece in enumerate(pieces):

                db.chunks.insert_one({
                    "_id": f"{document['doc_id']}_{size}_{i}",
                    "doc_id": document["doc_id"],
                    "chunk_size": size,
                    "overlap": overlap,
                    "chunk_no": i,
                    "source": document["source"],
                    "text": piece
                })

        count = db.chunks.count_documents({
            "chunk_size": size
        })

        print(
            f"Chunk size {size}: {count} chunks created"
        )


# ---------------- STEP 5: MAIN FUNCTION ----------------

def main():

    try:

        mongo = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=3000
        )

        # Check MongoDB connection
        mongo.admin.command("ping")

        print("MongoDB connected successfully!")

        db = mongo["rag_lab"]

        print("\nPROGRAM 14: DOCUMENT INGESTION")

        ingest(db)

        print("\nIngestion completed successfully!")

        print(
            "Total documents:",
            db.documents.count_documents({})
        )

        print(
            "Total chunks:",
            db.chunks.count_documents({})
        )

        mongo.close()

    except Exception as e:

        print("Error:", e)


if __name__ == "__main__":
    main()
