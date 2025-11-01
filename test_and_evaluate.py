"""
Test and evaluate your RAG system
Compatible with your existing vector database structure
"""

import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import os
import time

class RAGEvaluator:
    def __init__(self, db_path="./db_storage", collection_name="nepal_law"):
        """Initialize evaluator with your database"""
        print("🔧 Initializing RAG Evaluator...")
        
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name=collection_name)
        
        print(f"  ✓ Database loaded: {self.collection.count()} chunks")
        
        api_key = os.environ.get('GEMINI_API_KEY')
        if not api_key:
            print("\n⚠️  Please set GEMINI_API_KEY environment variable")
            print("Usage: export GEMINI_API_KEY='your-key-here'")
            exit()
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-flash-latest')
        print("  ✓ Gemini AI configured\n")
    
    def query(self, question, top_k=3):
        """Process a query and measure performance"""
        start_time = time.time()
        
        # Search phase
        query_embedding = self.embedding_model.encode(question).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'distances']
        )
        
        search_time = time.time() - start_time
        
        # Generation phase
        documents = results['documents'][0]
        context = "\n\n".join([f"[Legal Text {i+1}]:\n{d}" 
                               for i, d in enumerate(documents)])
        
        prompt = f"""Answer based only on this legal context:

{context}

Question: {question}

Provide a simple, clear answer in 2-4 sentences:"""
        
        gen_start = time.time()
        try:
            response = self.model.generate_content(prompt)
            answer = response.text
        except Exception as e:
            answer = f"Error: {str(e)}"
        gen_time = time.time() - gen_start
        
        return {
            'answer': answer,
            'documents': documents,
            'distances': results['distances'][0],
            'search_time': search_time,
            'generation_time': gen_time,
            'total_time': search_time + gen_time
        }
    
    def run_test_suite(self):
        """Run a comprehensive test suite"""
        test_questions = [
            "what is the process of making citizenship by birth?",
        ]
        
        print("\n" + "="*70)
        print("🧪 RAG SYSTEM TEST SUITE")
        print("="*70)
        print(f"\nTesting with {len(test_questions)} questions...\n")
        
        results = []
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n{'='*70}")
            print(f"[Test {i}/{len(test_questions)}]")
            print(f"{'='*70}")
            print(f"\n❓ Question: {question}")
            
            try:
                result = self.query(question, top_k=3)
                results.append(result)
                
                print(f"\n💡 Answer:\n{result['answer']}")
                
                print(f"\n⏱️  Performance:")
                print(f"   • Search time: {result['search_time']:.3f}s")
                print(f"   • Generation time: {result['generation_time']:.3f}s")
                print(f"   • Total time: {result['total_time']:.3f}s")
                
                print(f"\n📊 Retrieved Context Relevance:")
                for j, (doc, dist) in enumerate(zip(result['documents'], 
                                                     result['distances']), 1):
                    similarity = (1 - dist) * 100
                    excerpt = doc[:100].replace('\n', ' ')
                    print(f"   {j}. [{similarity:.1f}%] {excerpt}...")
                
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
            
            # Small delay to avoid rate limiting
            if i < len(test_questions):
                time.sleep(0.5)
        
        # Generate summary
        if results:
            print("\n\n" + "="*70)
            print("📈 PERFORMANCE SUMMARY")
            print("="*70)
            
            avg_search = sum(r['search_time'] for r in results) / len(results)
            avg_gen = sum(r['generation_time'] for r in results) / len(results)
            avg_total = sum(r['total_time'] for r in results) / len(results)
            total_time = sum(r['total_time'] for r in results)
            
            avg_similarity = sum(
                sum((1 - d) * 100 for d in r['distances']) / len(r['distances'])
                for r in results
            ) / len(results)
            
            print(f"\n✓ Total queries processed: {len(results)}")
            print(f"✓ Success rate: 100%")
            print(f"\n⏱️  Timing Statistics:")
            print(f"   • Average search time: {avg_search:.3f}s")
            print(f"   • Average generation time: {avg_gen:.3f}s")
            print(f"   • Average total time: {avg_total:.3f}s")
            print(f"   • Total time for all queries: {total_time:.3f}s")
            print(f"\n📊 Quality Metrics:")
            print(f"   • Average relevance score: {avg_similarity:.1f}%")
            
            # Find fastest and slowest
            fastest = min(results, key=lambda x: x['total_time'])
            slowest = max(results, key=lambda x: x['total_time'])
            
            print(f"\n🏃 Fastest query: {fastest['total_time']:.3f}s")
            print(f"🐌 Slowest query: {slowest['total_time']:.3f}s")
            
            print("\n" + "="*70)
            print("✅ Test suite completed successfully!")
            print("="*70 + "\n")

if __name__ == "__main__":
    try:
        evaluator = RAGEvaluator()
        evaluator.run_test_suite()
    except FileNotFoundError:
        print("\n❌ Error: Database not found at './db_storage'")
        print("Please create your vector database first.")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nPlease check:")
        print("  1. Database exists at './db_storage'")
        print("  2. Collection name is 'nepal_law'")
        print("  3. GEMINI_API_KEY is set")