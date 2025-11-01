"""
Quick test script to verify your RAG system setup
Run this first to check if everything is working
"""

import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import os

def check_database():
    """Check if database exists and has data"""
    print("\n1️⃣ Checking Vector Database...")
    try:
        client = chromadb.PersistentClient(path="./db_storage")
        collection = client.get_collection(name="nepal_law")
        count = collection.count()
        print(f"   ✓ Database found at './db_storage'")
        print(f"   ✓ Collection 'nepal_law' exists")
        print(f"   ✓ Contains {count} chunks")
        return True, collection
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        print("   → Run your vector database creation script first")
        return False, None

def check_embedding_model():
    """Check if embedding model loads"""
    print("\n2️⃣ Checking Embedding Model...")
    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("   ✓ Embedding model loaded successfully")
        return True, model
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        print("   → Install: pip install sentence-transformers")
        return False, None

def check_gemini_api():
    """Check if Gemini API is configured"""
    print("\n3️⃣ Checking Gemini API...")
    api_key = os.environ.get('GEMINI_API_KEY')
    
    if not api_key:
        print("   ❌ GEMINI_API_KEY not found in environment")
        print("   → Set it: export GEMINI_API_KEY='your-key-here'")
        print("   → Get key: https://makersuite.google.com/app/apikey")
        return False, None
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-flash-latest')
        print("   ✓ Gemini API configured successfully")
        return True, model
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        print("   → Check if your API key is valid")
        return False, None

def run_quick_test(collection, embedding_model, gemini_model):
    """Run a quick end-to-end test"""
    print("\n4️⃣ Running End-to-End Test...")
    
    test_query = "How should I apply for Citizenship?"
    print(f"   Test query: '{test_query}'")
    
    try:
        # Search
        print("\n   → Searching database...")
        query_embedding = embedding_model.encode(test_query).tolist()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=2,
            include=['documents', 'distances']
        )
        
        documents = results['documents'][0]
        distances = results['distances'][0]
        
        print(f"   ✓ Found {len(documents)} relevant chunks")
        for i, (doc, dist) in enumerate(zip(documents, distances), 1):
            similarity = (1 - dist) * 100
            print(f"      {i}. Similarity: {similarity:.1f}%")
        
        # Generate
        print("\n   → Generating answer...")
        context = "\n\n".join([f"[Context {i+1}]: {d}" 
                               for i, d in enumerate(documents)])
        
        prompt = f"""Based only on this legal text:

{context}

Question: {test_query}

Answer in 2-3 simple sentences:"""
        
        response = gemini_model.generate_content(prompt)
        answer = response.text
        
        print(f"   ✓ Answer generated successfully\n")
        print("   " + "="*66)
        print(f"   ANSWER: {answer}")
        print("   " + "="*66)
        
        return True
        
    except Exception as e:
        print(f"\n   ❌ Error: {str(e)}")
        return False

def main():
    """Main test function"""
    print("\n" + "="*70)
    print("🧪 RAG SYSTEM SETUP VERIFICATION")
    print("="*70)
    
    all_checks = []
    
    # Run all checks
    db_ok, collection = check_database()
    all_checks.append(db_ok)
    
    emb_ok, embedding_model = check_embedding_model()
    all_checks.append(emb_ok)
    
    api_ok, gemini_model = check_gemini_api()
    all_checks.append(api_ok)
    
    # Run end-to-end test if all checks passed
    if all(all_checks):
        test_ok = run_quick_test(collection, embedding_model, gemini_model)
        all_checks.append(test_ok)
    
    # Final summary
    print("\n" + "="*70)
    print("📊 VERIFICATION SUMMARY")
    print("="*70)
    
    checks = [
        ("Vector Database", all_checks[0] if len(all_checks) > 0 else False),
        ("Embedding Model", all_checks[1] if len(all_checks) > 1 else False),
        ("Gemini API", all_checks[2] if len(all_checks) > 2 else False),
        ("End-to-End Test", all_checks[3] if len(all_checks) > 3 else False)
    ]
    
    for check_name, passed in checks:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {status} - {check_name}")
    
    print("\n" + "="*70)
    
    if all(all_checks):
        print("🎉 SUCCESS! Your RAG system is ready to use!")
        print("\nNext steps:")
        print("   → Run: python interactive_chatbot.py")
        print("   → Or: python complete_rag_system.py")
        print("="*70 + "\n")
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
        print("="*70 + "\n")

if __name__ == "__main__":
    main()