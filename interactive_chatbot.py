"""
Interactive CLI Chatbot for Nepal Constitution
Compatible with your existing vector database
Run this to chat with your RAG system!
"""

import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import os

class NepalConstitutionChatbot:
    def __init__(self, db_path="./db_storage", 
                 collection_name="nepal_law"):
        """Initialize chatbot with your database"""
        print("\n🔧 Initializing chatbot...")
        
        # Load models
        print("  └─ Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Connect to database
        print("  └─ Connecting to database...")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name=collection_name)
        print(f"  └─ Found {self.collection.count()} chunks in database")
        
        # Configure Gemini
        print("  └─ Configuring Gemini AI...")
        api_key = os.environ.get('GEMINI_API_KEY')
        if not api_key:
            print("\n⚠️  WARNING: GEMINI_API_KEY not found in environment variables")
            print("Please set it using: export GEMINI_API_KEY='your-key-here'")
            print("Get your key from: https://makersuite.google.com/app/apikey\n")
            api_key = input("Or enter your API key now: ").strip()
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-flash-latest')
        print("\n✓ Chatbot initialized successfully!\n")
    
    def query(self, question, top_k=3):
        """Process user query"""
        # Search for relevant chunks
        query_embedding = self.embedding_model.encode(question).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=['documents', 'distances']
        )
        
        # Extract documents
        documents = results['documents'][0]
        distances = results['distances'][0]
        
        # Create context
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(f"[Legal Text {i}]:\n{doc}")
        
        context = "\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""You are a helpful assistant for Nepalese citizens who need to understand their constitutional rights and laws.

Answer the question based ONLY on this legal text. Use simple language that anyone can understand.

Legal Context:
---
{context}
---

Question: {question}

Provide a clear, simple answer in 2-4 sentences:"""
        
        # Generate answer
        try:
            response = self.model.generate_content(prompt)
            answer = response.text
        except Exception as e:
            answer = f"Sorry, I encountered an error: {str(e)}"
        
        # Prepare sources with similarity scores
        sources = []
        for i, (doc, dist) in enumerate(zip(documents, distances), 1):
            similarity = (1 - dist) * 100
            excerpt = doc[:150] + "..." if len(doc) > 150 else doc
            sources.append({
                'rank': i,
                'similarity': f"{similarity:.1f}%",
                'excerpt': excerpt
            })
        
        return {
            'answer': answer,
            'sources': sources
        }
    
    def run(self):
        """Run interactive chatbot"""
        print("\n" + "="*70)
        print("🇳🇵 Nepal Constitution Assistant Chatbot")
        print("="*70)
        print("\nAsk questions about your constitutional rights and laws!")
        print("\nCommands:")
        print("  • Type your question and press Enter")
        print("  • 'help' - Show example questions")
        print("  • 'quit' or 'exit' - Stop the chatbot\n")
        
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Check for commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Thank you for using the Constitution Assistant!")
                    print("Stay informed about your rights! 🇳🇵")
                    break
                
                if user_input.lower() == 'help':
                    print("\n📝 Example questions you can ask:")
                    print("  • What are my rights if I am arrested?")
                    print("  • Can I practice any religion freely?")
                    print("  • What is freedom of expression?")
                    print("  • Do I have the right to education?")
                    print("  • What protections exist against torture?")
                    print("  • Can I move freely within Nepal?")
                    print()
                    continue
                
                # Process query
                print("\n🤔 Searching and thinking...\n")
                result = self.query(user_input, top_k=3)
                
                # Display answer
                print("🤖 Assistant:")
                print(f"{result['answer']}\n")
                
                # Ask if user wants to see sources
                show_sources = input("📚 Show source references? (y/n): ").lower()
                if show_sources == 'y':
                    print("\n" + "-"*70)
                    print("Sources (Retrieved from database):")
                    print("-"*70)
                    for source in result['sources']:
                        print(f"\n  [{source['rank']}] Relevance: {source['similarity']}")
                        print(f"      {source['excerpt']}")
                    print()
                
                print()
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
                print("Please try again.\n")

if __name__ == "__main__":
    try:
        chatbot = NepalConstitutionChatbot()
        chatbot.run()
    except FileNotFoundError:
        print("\n❌ Error: Database not found!")
        print("Make sure './db_storage' directory exists with your vector database.")
        print("Run your vector database creation script first.")
    except Exception as e:
        print(f"\n❌ Failed to initialize chatbot: {str(e)}")
        print("\nPlease check:")
        print("  1. Vector database exists at './db_storage'")
        print("  2. Collection name is 'nepal_law'")
        print("  3. GEMINI_API_KEY is set correctly")