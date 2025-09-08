# import os
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from utils.pdf_utils import load_policies
 
# def build_vectorstore(policy_dir="data/policies", index_dir="vectorstore/faiss_index"):
#     # Load docs
#     docs = load_policies(policy_dir)
 
#     # Split into chunks
#     splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
#     chunks = splitter.split_documents(docs)
 
#     # Embeddings
#     embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
 
#     # Create FAISS DB
#     db = FAISS.from_documents(chunks, embeddings)
#     db.save_local(index_dir)
#     print(f"✅ Vector DB saved at {index_dir}")
 
# if __name__ == "__main__":
#     build_vectorstore()



import os
import numpy as np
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

    # Load SentenceTransformer model
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Compute embeddings for each chunk
    embeddings_list = [model.encode(chunk.page_content) for chunk in chunks]

    # Convert to NumPy array
    embeddings_array = np.vstack(embeddings_list)

    # Create FAISS vector store directly
    db = FAISS.from_texts(
        [chunk.page_content for chunk in chunks],
        embedding_function=lambda texts: model.encode(texts)
    )
    
    db.save_local(index_dir)
    print(f"✅ Vector DB saved at {index_dir}")

if __name__ == "__main__":
    build_vectorstore()
