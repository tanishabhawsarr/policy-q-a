from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()


# -------------------------
# Custom embeddings wrapper
# -------------------------
class STEmbeddings:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return [np.array(x) for x in self.model.encode(texts, convert_to_numpy=True)]

    def embed_query(self, text):
        return np.array(self.model.encode(text, convert_to_numpy=True))

    def __call__(self, texts):
        """FAISS expects embeddings to be callable"""
        if isinstance(texts, list):
            return self.embed_documents(texts)
        else:
            return self.embed_query(texts)

# -------------------------
# Load bot function
# -------------------------
def load_bot(index_dir="vectorstore/faiss_index"):
    # Initialize embeddings
    embeddings = STEmbeddings()

    # Load FAISS index
    db = FAISS.load_local(
        index_dir,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    # Memory for human-like conversation
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    # LLM (Groq)
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.getenv("GROQ_API_KEY")
    )

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=db.as_retriever(search_kwargs={"k": 3}),
        memory=memory,
        verbose=False
    )

    return qa_chain
