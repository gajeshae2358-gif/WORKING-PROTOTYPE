
import streamlit as st
import chromadb
import uuid
import pymupdf

from llama_index.core import (
    Document,
    VectorStoreIndex,
    Settings,
    StorageContext
)

from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Fast RAG Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Fast PDF RAG Assistant")
st.write("Upload a PDF and get quick answers using AI.")


# ---------------- MODEL CONFIGURATION ----------------

Settings.llm = Ollama(
    model="llama3.2:1b",
    request_timeout=300.0,
    temperature=0.1,
    additional_kwargs={
        "num_predict": 150
    }
)

Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url="http://127.0.0.1:11434",
    request_timeout=300.0
)


# ---------------- SESSION STATE ----------------

if "query_engine" not in st.session_state:
    st.session_state.query_engine = None

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# ---------------- PDF UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file:

    file_size_kb = len(uploaded_file.getvalue()) / 1024

    st.info(
        f"File: {uploaded_file.name} | "
        f"Size: {file_size_kb:.2f} KB"
    )


# ---------------- PDF PROCESSING ----------------

if uploaded_file:

    if st.button("Process PDF", type="primary"):

        with st.spinner("Processing PDF and creating embeddings..."):

            try:

                # Extract readable text using PyMuPDF

                pdf = pymupdf.open(
                    stream=uploaded_file.getvalue(),
                    filetype="pdf"
                )

                documents = []

                for page_number, page in enumerate(pdf):

                    text = page.get_text("text")

                    if text.strip():

                        documents.append(
                            Document(
                                text=text,
                                metadata={
                                    "file_name": uploaded_file.name,
                                    "page_number": page_number + 1
                                }
                            )
                        )

                pdf.close()

                if not documents:
                    st.error("No readable content found in this PDF.")
                    st.stop()

                # Create a fresh ChromaDB collection

                client = chromadb.EphemeralClient()

                collection_name = (
                    "rag_" + uuid.uuid4().hex[:20]
                )

                collection = client.create_collection(
                    name=collection_name
                )

                # Connect ChromaDB with LlamaIndex

                vector_store = ChromaVectorStore(
                    chroma_collection=collection
                )

                storage_context = StorageContext.from_defaults(
                    vector_store=vector_store
                )

                # Create embeddings and vector index

                index = VectorStoreIndex.from_documents(
                    documents,
                    storage_context=storage_context
                )

                # Retrieve relevant chunks

                st.session_state.query_engine = (
                    index.as_query_engine(
                        similarity_top_k=2
                    )
                )

                st.session_state.processed_file = uploaded_file.name

                st.success("PDF processed successfully!")

                st.write(
                    f"Document pages extracted: {len(documents)}"
                )

                st.info("Your PDF is ready for questions.")

            except Exception as e:

                st.error(f"PDF Processing Error: {e}")


# ---------------- QUESTION ANSWERING ----------------

if st.session_state.query_engine is not None:

    st.divider()

    st.subheader("💬 Ask Your PDF")

    question = st.text_input(
        "Enter your question:"
    )

    if st.button("Get Answer", type="primary"):

        if question.strip():

            with st.spinner("Generating your answer..."):

                try:

                    response = (
                        st.session_state.query_engine.query(
                            question
                        )
                    )

                    st.success("Answer generated!")

                    st.subheader("🤖 AI Answer")

                    st.write(str(response))

                    st.subheader("📄 Retrieved Sources")

                    for i, source in enumerate(
                        response.source_nodes,
                        start=1
                    ):

                        with st.expander(f"Source {i}"):

                            
                                                    st.subheader("📄 Retrieved Sources")

                    for i, source in enumerate(
                        response.source_nodes,
                        start=1
                    ):

                        with st.expander(f"Source {i}"):

                            st.text(source.node.get_content())

                            if source.score is not None:

                                st.caption(
                                    f"Similarity score: "
                                    f"{source.score:.4f}"
                                )
                            

                            if source.score is not None:

                                st.caption(
                                    f"Similarity score: "
                                    f"{source.score:.4f}"
                                )

                except Exception as e:

                    st.exception(e)

        else:

            st.warning("Please enter your question.")


st.divider()

st.caption(
    "Powered by PyMuPDF + LlamaIndex + ChromaDB + Ollama + Streamlit"
)
