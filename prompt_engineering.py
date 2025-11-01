def create_prompt(user_query, context_chunks):
    """
    Create a structured prompt for the LLM
    
    Args:
        user_query (str): User's question
        context_chunks (list): List of relevant text chunks from database
    
    Returns:
        str: Formatted prompt
    """
    
    # Combine all context chunks with numbering
    context = "\n\n".join([f"[Context {i+1}]:\n{chunk}" 
                           for i, chunk in enumerate(context_chunks)])
    
    # Create the prompt
    prompt = f"""**System Instruction:** 
You are a helpful assistant for Nepalese citizens who need to understand their constitutional rights and laws.

Your job is to:
1. Answer the user's question in simple, easy-to-understand language (Nepali or English)
2. Base your answer ONLY on the provided legal text below
3. Do not make anything up or add information not in the context
4. Explain complex legal terms in simple words that anyone can understand
5. Keep your answer concise (2-4 sentences) but complete
6. If the provided context doesn't contain enough information to answer fully, say so clearly

**Provided Legal Text (Context):**
---
{context}
---

**User's Question:**
{user_query}

**Your Simplified Answer:**"""
    
    return prompt

# Example usage with your data structure
example_contexts = [
    "Article 20: Right relating to justice. (2) Every person who is arrested shall be informed of the reason for such arrest immediately and shall be produced before a judicial authority within twenty-four hours of such arrest.",
    "Article 22: Right against torture. (1) No person who is arrested, detained, or imprisoned shall be subjected to physical or mental torture, or to cruel, inhuman or degrading treatment."
]

prompt = create_prompt("What are my rights if I am arrested?", example_contexts)
print(prompt)
print("\n" + "="*70)
print("Prompt created successfully!")