from dotenv import load_dotenv
import os
import tempfile



load_dotenv()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

def get_vectorstore():
    embedding_model = get_embedding_model()
    try:
        if os.path.exists(DB_FAISS_PATH):
            db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
            return db
        else:
            return None
    except Exception as e:
        st.error(f"Error loading vector store: {e}")
        return None

def process_pdf_file(uploaded_file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200
        )
        text_chunks = text_splitter.split_documents(documents)
        
        os.unlink(tmp_path)
        
        return text_chunks
    except Exception as e:
        st.error(f"Error processing PDF: {e}")
        return []

def train_with_files(uploaded_files):
    embedding_model = get_embedding_model()
    all_chunks = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        chunks = process_pdf_file(uploaded_file)
        
        if chunks:
            all_chunks.extend(chunks)
            st.success(f"✓ {uploaded_file.name}: Extracted {len(chunks)} chunks")
        else:
            st.warning(f"✗ {uploaded_file.name}: No content extracted")
        
        progress_bar.progress((idx + 1) / len(uploaded_files))
    
    if not all_chunks:
        st.error("No text chunks extracted from any files")
        return False
    
    try:
        status_text.text("Updating knowledge base...")
        
        if os.path.exists(DB_FAISS_PATH):
            existing_db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
            new_db = FAISS.from_documents(all_chunks, embedding_model)
            existing_db.merge_from(new_db)
            existing_db.save_local(DB_FAISS_PATH)
            st.success(f"✓ Added {len(all_chunks)} chunks to existing knowledge base")
        else:
            db = FAISS.from_documents(all_chunks, embedding_model)
            db.save_local(DB_FAISS_PATH)
            st.success(f"✓ Created new knowledge base with {len(all_chunks)} chunks")
        
        status_text.text("✓ Training complete!")
        progress_bar.empty()
        return True
        
    except Exception as e:
        st.error(f"Error updating knowledge base: {e}")
        return False

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt

def main():
    st.set_page_config(page_title="NIT KKR Chatbot", page_icon="🎓", layout="wide")
    
    st.title("🎓 NIT KKR Chatbot")
    st.caption("Ask me anything about NIT Kurukshetra!")
    
    st.markdown("---")
    st.header("📚 Knowledge Base Management")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_files = st.file_uploader(
            "Upload PDF files to train the chatbot",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF files to add to the knowledge base"
        )
    
    with col2:
        st.write("")
        st.write("") 
        if uploaded_files:
            if st.button("🚀 Train Chatbot", type="primary", use_container_width=True):
                with st.spinner("Training in progress..."):
                    success = train_with_files(uploaded_files)
                    if success:
                        st.balloons()
                        st.info("You can now ask questions based on the uploaded documents!")
        
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    st.subheader("📊 Knowledge Base Status")
    if os.path.exists(DB_FAISS_PATH):
        st.success("✓ Knowledge base loaded and ready to answer questions")
    else:
        st.warning("⚠ No knowledge base found. Upload PDFs to create one.")
    
    st.markdown("---")
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])
    
    prompt = st.chat_input("Ask your question here...")
    
    if prompt:
        vectorstore = get_vectorstore()
        if vectorstore is None:
            st.error("⚠ Please upload PDF files first to create a knowledge base!")
            st.stop()
        
        with st.chat_message('user'):
            st.markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        
        with st.chat_message('assistant'):
            with st.spinner("Thinking..."):
                CUSTOM_PROMPT_TEMPLATE = """
You are a helpful assistant for NIT Kurukshetra (National Institute of Technology, Kurukshetra).
Use the pieces of information provided in the context to answer questions about NIT KKR including admissions, 
courses, campus facilities, placements, faculty, events, and other college-related information.

If you don't know the answer, just say that you don't know, don't try to make up an answer. 
Only provide information from the given context about NIT Kurukshetra.

Context: {context}
Question: {question}

Provide a helpful and informative answer directly:
"""
                
                try:
                    qa_chain = RetrievalQA.from_chain_type(
                        llm=ChatGroq(
                            model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
                            temperature=0.0,
                            groq_api_key=GROQ_API_KEY,
                        ),
                        chain_type="stuff",
                        retriever=vectorstore.as_retriever(search_kwargs={'k': 3}),
                        return_source_documents=True,
                        chain_type_kwargs={'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
                    )
                    
                    response = qa_chain.invoke({'query': prompt})
                    result = response["result"]
                    source_documents = response["source_documents"]
                    
                    st.markdown(result)
                    
                    if source_documents:
                        with st.expander("📄 View Source Documents"):
                            for i, doc in enumerate(source_documents, 1):
                                st.markdown(f"**Source {i}:**")
                                st.text(doc.page_content[:300] + "...")
                                if hasattr(doc, 'metadata') and doc.metadata:
                                    st.caption(f"Metadata: {doc.metadata}")
                                st.divider()
                    
                    result_to_save = result
                    st.session_state.messages.append({'role': 'assistant', 'content': result_to_save})
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("Please make sure the knowledge base is properly loaded and try again.")

if __name__ == "__main__":
    main()
