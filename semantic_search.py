"""
Semantic Search - Standalone Script
This script demonstrates how semantic search works
"""

import chromadb
from sentence_transformers import SentenceTransformer

# Initialize embedding model and database
print("Loading embedding model and database...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="./db_storage")
collection = client.get_collection(name="nepal_law")
print(f"✓ Loaded database with {collection.count()} chunks\n")

def semantic_search(query, collection, embedding_model, top_k=3):
    """
    Search vector database for most relevant chunks
    
    Args:
        query (str): User's question
        collection: ChromaDB collection
        embedding_model: SentenceTransformer model
        top_k (int): Number of results to return
    
    Returns:
        dict: Search results with documents and distances
    """
    # Create query embedding
    query_embedding = embedding_model.encode(query).tolist()
    
    # Search the database
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=['documents', 'distances']
    )
    
    return results

# Example usage
if __name__ == "__main__":
    # Test with multiple queries
    test_queries = [
        "What is the minimum age to apply for the citizenship?"
    ]
    
    for query in test_queries:
        print("="*70)
        print(f"🔍 Search Query: '{query}'")
        print("="*70)
        
        search_results = semantic_search(query, collection, embedding_model, top_k=3)
        
        print(f"\nFound {len(search_results['documents'][0])} relevant chunks:\n")
        
        for i, (doc, distance) in enumerate(zip(
            search_results['documents'][0],
            search_results['distances'][0]
        ), 1):
            similarity_score = (1 - distance) * 100
            print(f"--- Result {i} (Similarity: {similarity_score:.2f}%) ---")
            print(f"Text: {doc[:300]}...")
            print()
        
        print()