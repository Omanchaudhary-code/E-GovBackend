import google.generativeai as genai
import os

# Configure Gemini API
# Get your API key from: https://makersuite.google.com/app/apikey
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', 'AIzaSyAeHdEmVYcWuoHKmhp8_Jeyxu7CTdMKi44')
genai.configure(api_key=GEMINI_API_KEY)

# Initialize the model
model = genai.GenerativeModel('gemini-flash-latest')

def generate_answer_gemini(prompt):
    """
    Generate answer using Gemini model
    
    Args:
        prompt (str): Complete prompt with context and question
    
    Returns:
        str: Generated answer
    """
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating response: {str(e)}"

# Example usage
example_prompt = """**System Instruction:** 
You are a helpful assistant for Nepalese citizens.

**Provided Legal Text:**
Article 20: Right relating to justice. Every person who is arrested shall be informed of the reason for such arrest.

**User's Question:**
What happens when I am arrested?

**Your Simplified Answer:**"""

answer = generate_answer_gemini(example_prompt)
print(f"Generated Answer:\n{answer}")