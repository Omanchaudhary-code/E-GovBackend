import chromadb
from sentence_transformers import SentenceTransformer

# Initialize the same embedding model from Part 1
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Connect to your existing ChromaDB (matching your structure)
client = chromadb.PersistentClient(path="./db_storage")

# Get your collection (matching your collection name)
collection = client.get_collection(name="nepal_law")

print(f"✓ Database loaded successfully!")
print(f"✓ Total documents in collection: {collection.count()}")