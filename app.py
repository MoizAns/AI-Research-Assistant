import streamlit as st

from utils.loader import load_multiple_pdfs
from utils.chunkers import split_documents
from utils.embeddings import create_vectorstore
from utils.retriever import get_retriever
from utils.chain import create_qa_chain

st.set_page_config(page_title="AI Research Assistant")

st.title("📚 AI Research Assistant")

with st.sidebar:

    st.header("📄 Upload Research Papers")

    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True
    )

qa_chain = None

if uploaded_files:

    st.success(f"{len(uploaded_files)} PDF(s) uploaded")

    for pdf in uploaded_files:
        st.write("📄", pdf.name)

    with st.spinner("Processing PDFs..."):

        docs = load_multiple_pdfs(uploaded_files)

        chunks = split_documents(docs)

        db = create_vectorstore(chunks)

        retriever = get_retriever(db)

        qa_chain = create_qa_chain(retriever)

    st.success("✅ Documents processed successfully!")



question = st.text_input("Ask Anything...!")

if st.button("Ask"):

    if qa_chain is None:
        st.warning("Please upload and process PDF(s) first.")

    elif question.strip() == "":
        st.warning("Please enter a question.")

    else:

        with st.spinner("Thinking..."):

            response = qa_chain.invoke(
                question
            )

        st.subheader("Answer")

        st.write(response)