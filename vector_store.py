import os
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from utils.pdf_utils import load_policies

def build_vectorstore(policy_dir="data/policies", index_dir="vectorstore/faiss_index"):
    # Load documents
    docs = load_policies(policy_dir)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Load SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Create FAISS with direct embeddings
    db = FAISS.from_texts(
        [chunk.page_content for chunk in chunks],
        embedding_function=lambda texts: model.encode(texts, convert_to_numpy=True)
    )

    # Save the index
    db.save_local(index_dir)
    print(f"✅ Vector DB saved at {index_dir}")

if __name__ == "__main__":
    build_vectorstore()
