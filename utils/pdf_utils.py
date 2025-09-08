from langchain.document_loaders import PyPDFLoader
from langchain.docstore.document import Document
import os

def load_policies(policy_dir="data/policies"):
    """Load all PDFs from the policy_dir and return as LangChain Documents."""
    docs = []
    for file_name in os.listdir(policy_dir):
        if file_name.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(policy_dir, file_name))
            docs.extend(loader.load())
    return docs
