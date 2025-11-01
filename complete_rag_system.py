import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import os

class NepalConstitutionRAG:
    """
    Complete RAG system for Nepal Constitution queries
    Compatible with your existing vector database structure
    """
    
    def __init__(self, db_path="./db_storage", 
                 collection_name="nepal_law",
                 gemini_api_key=None):
        """
        Initialize the RAG system
        """
        # Load embedding model
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Connect to vector database
        print("Connecting to vector database...")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name=collection_name)
        
        # Configure LLM
        print("Configuring LLM...")
        api_key = gemini_api_key or os.environ.get('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("Please provide GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-flash-latest')
        
        print(f"✓ RAG system initialized successfully!")
        print(f"✓ Database contains {self.collection.count()} chunks\n")
    
    def search_context(self, query, top_k=3):
        """
        Search for relevant context from vector database
        """
        # Create query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Search database
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'distances']  # No metadata in your DB
        )
        
        return results
    
    def create_prompt(self, user_query, search_results):
        """
        Create structured prompt for LLM
        """
        # Extract documents from search results
        documents = search_results['documents'][0]
        
        # Format context with numbering
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Legal Text {i}]:\n{doc}")
        
        context = "\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""**System Instruction:** 
You are a helpful assistant for Nepalese citizens who need to understand their constitutional rights and laws.

Your responsibilities:
1. Answer ONLY based on the provided legal text below
2. Explain in simple, clear language that anyone can understand
3. Do not add information not present in the context
4. If you cannot answer based on the context, clearly state that
5. Keep your answer concise (2-4 sentences) but complete
6. Use simple words to explain legal terms

**Provided Legal Text (Context):**
---
{context}
---

**User's Question:**
{user_query}

**Your Simplified Answer:**"""
        
        return prompt
    
    def generate_answer(self, prompt):
        """
        Generate answer using LLM
        """
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def query(self, user_question, top_k=3, show_sources=True):
        """
        Complete RAG pipeline: query -> search -> generate
        
        Args:
            user_question (str): User's question
            top_k (int): Number of context chunks to retrieve
            show_sources (bool): Whether to display source information
        
        Returns:
            dict: Answer and metadata
        """
        print(f"🔍 Processing query: '{user_question}'\n")
        
        # Step 1: Search for relevant context
        print("Step 1: Searching vector database...")
        search_results = self.search_context(user_question, top_k)
        
        # Step 2: Create prompt
        print("Step 2: Creating prompt...")
        prompt = self.create_prompt(user_question, search_results)
        
        # Step 3: Generate answer
        print("Step 3: Generating answer...\n")
        answer = self.generate_answer(prompt)
        
        # Prepare response
        response = {
            'question': user_question,
            'answer': answer,
            'sources': []
        }
        
        # Add source information
        if show_sources:
            for i, (doc, dist) in enumerate(zip(
                search_results['documents'][0],
                search_results['distances'][0]
            ), 1):
                response['sources'].append({
                    'rank': i,
                    'similarity': f"{(1 - dist) * 100:.1f}%",
                    'excerpt': doc[:200] + "..." if len(doc) > 200 else doc
                })
        
        return response
    
    def display_response(self, response):
        """
        Display the response in a formatted way
        """
        print("=" * 70)
        print("📋 QUESTION:")
        print(f"{response['question']}\n")
        
        print("💡 ANSWER:")
        print(f"{response['answer']}\n")
        
        if response['sources']:
            print("📚 SOURCES (Retrieved Context):")
            for source in response['sources']:
                print(f"\n  [{source['rank']}] Similarity: {source['similarity']}")
                print(f"      {source['excerpt']}")
        
        print("=" * 70)


# ============= USAGE EXAMPLE =============

if __name__ == "__main__":
    # Initialize RAG system
    # Option 1: Set environment variable first
    # export GEMINI_API_KEY='your-api-key-here'
    
    # Option 2: Pass directly (not recommended for production)
    rag = NepalConstitutionRAG(gemini_api_key="AIzaSyAeHdEmVYcWuoHKmhp8_Jeyxu7CTdMKi44")
    
    # Example queries
    queries = [
        "what is the minimum age to apply for citizenship?"
    ]
    
    # Process each query
    for query in queries:
        response = rag.query(query, top_k=3, show_sources=True)
        rag.display_response(response)
        print("\n")