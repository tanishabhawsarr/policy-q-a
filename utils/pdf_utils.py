import os
from langchain_community.document_loaders import PyPDFLoader
 
def load_policies(policy_dir):
    docs = []
    for file in os.listdir(policy_dir):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(policy_dir, file))
            docs.extend(loader.load())
    return docs