import chromadb
from sentence_transformers import SentenceTransformer
import json
import os

print("Starting to build vector store...")

# --- 1. Load Chunks ---
# Ensure the chunks.json file exists
if not os.path.exists('chunks.json'):
    print("Error: 'chunks.json' not found.")
    print("Please run the 'process_data.py' script from Phase 1 first.")
    exit()

print("Loading chunks from 'chunks.json'...")
try:
    with open('chunks.json', 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    
    if not isinstance(chunks_data, list) or not all(isinstance(chunk, str) for chunk in chunks_data):
        print("Error: 'chunks.json' is not in the expected format (a list of strings).")
        exit()
        
    print(f"Loaded {len(chunks_data)} text chunks.")

except json.JSONDecodeError:
    print("Error: Could not decode 'chunks.json'. Make sure it is a valid JSON file.")
    exit()
except Exception as e:
    print(f"An error occurred loading chunks: {e}")
    exit()


# --- 2. Load Embedding Model ---
# This will download the model the first time you run it
print("Loading 'all-MiniLM-L6-v2' embedding model...")
try:
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Embedding model loaded successfully.")
except Exception as e:
    print(f"Error loading sentence transformer model: {e}")
    print("Please ensure you have an internet connection and 'sentence-transformers' is installed.")
    exit()

# --- 3. Init Vector DB ---
print("Initializing ChromaDB with persistent storage in './db_storage'...")
# This will create the 'db_storage' directory if it doesn't exist
try:
    client = chromadb.PersistentClient(path="./db_storage")
    # Get or create the collection
    collection = client.get_or_create_collection(name="nepal_law")
    print("Database client initialized and 'nepal_law' collection ensured.")
except Exception as e:
    print(f"Error initializing ChromaDB: {e}")
    print("Please ensure 'chromadb' is installed correctly.")
    exit()

# --- 4. Embed & Store Chunks ---
print(f"Embedding {len(chunks_data)} chunks and adding to database...")
print("This may take a few minutes depending on the number of chunks.")

total_chunks = len(chunks_data)
for i, chunk in enumerate(chunks_data):
    try:
        # Create the embedding for the chunk
        embedding = embedding_model.encode(chunk).tolist()
        
        # Add the chunk to the database collection
        collection.add(
            embeddings=[embedding],
            documents=[chunk],
            ids=[f'chunk_{i}']  # We need a unique ID for each chunk
        )
        
        # Print progress
        if (i + 1) % 100 == 0 or (i + 1) == total_chunks:
            print(f"Processed {i + 1} / {total_chunks} chunks...")

    except Exception as e:
        print(f"\nError processing chunk {i}: {e}")
        print("Skipping this chunk.")

print("\n------------------------------------------------")
print("Vector database built and saved to './db_storage'")
print(f"Total chunks added: {collection.count()}")
print("------------------------------------------------")