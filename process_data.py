"""
Document Processing Script for RAG Knowledge Base
Loads text files, chunks them, and saves to JSON format.
"""

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import os
from pathlib import Path


def load_documents(data_path='./data/'):
    """
    Load all text files from the specified directory.
    
    Args:
        data_path: Path to the directory containing text files
        
    Returns:
        List of loaded documents
    """
    print(f"Loading documents from: {data_path}")
    
    # Check if directory exists
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Directory '{data_path}' not found. Please create it and add .txt files.")
    
    # Load all .txt files from the directory
    loader = DirectoryLoader(
        data_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={'autodetect_encoding': True}
    )
    
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")
    
    if len(documents) == 0:
        print(f"Warning: No .txt files found in {data_path}")
    
    return documents


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Split documents into smaller chunks for processing.
    
    Args:
        documents: List of documents to split
        chunk_size: Maximum size of each chunk in characters
        chunk_overlap: Number of overlapping characters between chunks
        
    Returns:
        List of document chunks
    """
    print(f"Chunking documents (chunk_size={chunk_size}, overlap={chunk_overlap})...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    
    all_splits = text_splitter.split_documents(documents)
    print(f"Created {len(all_splits)} chunks")
    
    return all_splits


def save_chunks(chunks, output_file='chunks.json'):
    """
    Save chunks to a JSON file.
    
    Args:
        chunks: List of document chunks
        output_file: Path to output JSON file
    """
    print(f"Saving chunks to: {output_file}")
    
    # Extract text content from each chunk
    chunks_data = [split.page_content for split in chunks]
    
    # Save to JSON file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)
    
    print(f"Successfully saved {len(chunks_data)} chunks to {output_file}")
    
    # Print file size
    file_size = os.path.getsize(output_file)
    print(f"Output file size: {file_size:,} bytes ({file_size / 1024:.2f} KB)")


def main():
    """
    Main execution function.
    """
    try:
        # Configuration
        DATA_PATH = './data/'
        OUTPUT_FILE = 'chunks.json'
        CHUNK_SIZE = 500
        CHUNK_OVERLAP = 50
        
        print("=" * 60)
        print("Document Processing Pipeline")
        print("=" * 60)
        
        # Step 1: Load documents
        documents = load_documents(DATA_PATH)
        
        if len(documents) == 0:
            print("\nNo documents to process. Exiting.")
            return
        
        # Step 2: Chunk documents
        all_splits = chunk_documents(
            documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        
        # Step 3: Save chunks
        save_chunks(all_splits, OUTPUT_FILE)
        
        print("\n" + "=" * 60)
        print("Processing complete!")
        print("=" * 60)
        
        # Display sample chunk
        if len(all_splits) > 0:
            print("\nSample chunk (first 200 chars):")
            print("-" * 60)
            print(all_splits[0].page_content[:200] + "...")
            print("-" * 60)
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please create a './data/' directory and add your .txt files.")
    except Exception as e:
        print(f"\nAn error occurred: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()