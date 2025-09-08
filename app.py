import streamlit as st
from qa_bot import load_bot

st.set_page_config(page_title="Policy Q/A Bot", layout="wide")

st.title("📜 Policy Q/A Bot")
st.write("Ask questions about your company policies. I’ll give thoughtful, personalized, human-like answers.")

# Load bot
qa_chain = load_bot()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

query = st.text_input("💬 Ask your policy question here:")

if query:
    response = qa_chain({"question": query})
    st.session_state.chat_history.append((query, response["answer"]))

# Display chat
for q, a in st.session_state.chat_history:
    st.markdown(f"**You:** {q}")
    st.markdown(f"**Bot:** {a}")
    st.markdown("---")
