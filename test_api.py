import requests
import json

# Configuration
API_URL = "http://127.0.0.1:8000/api/query"

def test_query(query_text):
    """Test a single query against the API"""
    print(f"\n{'='*60}")
    print(f"🔍 Query: {query_text}")
    print(f"{'='*60}")
    
    payload = {"query": query_text}
    
    try:
        response = requests.post(API_URL, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        
        print("\n✅ Answer:")
        print(result.get('answer', 'No answer received'))
        
        # Show context if available
        if 'context_used' in result and result['context_used']:
            print("\n📚 Context used:")
            for i, context in enumerate(result['context_used'], 1):
                print(f"\n[Context {i}]")
                print(context[:200] + "..." if len(context) > 200 else context)
        
        return result
        
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the API. Is the server running?")
        print("   Start it with: python main.py")
    except requests.exceptions.Timeout:
        print("❌ Error: Request timed out")
    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP Error: {e}")
        try:
            error_detail = response.json()
            print(f"   Detail: {error_detail}")
        except:
            print(f"   Response: {response.text}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    
    return None

def test_health_check():
    """Test the health check endpoint"""
    print("\n🏥 Testing health check endpoint...")
    try:
        response = requests.get("http://127.0.0.1:8000/")
        response.raise_for_status()
        print("✅ Server is healthy!")
        print(json.dumps(response.json(), indent=2))
    except Exception as e:
        print(f"❌ Health check failed: {e}")

if __name__ == "__main__":
    print("🚀 Nepal Law API - Local Testing Suite")
    
    # Test health check
    test_health_check()
    
    # Test queries
    test_queries = [
        "What is the minimum age to get citizenship?"
    ]
    
    print("\n\n📝 Running test queries...")
    
    for query in test_queries:
        result = test_query(query)
        if result:
            input("\nPress Enter to continue to next query...")
    
    print("\n\n✨ Testing complete!")