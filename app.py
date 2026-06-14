import streamlit as st
import tempfile

from rag import (
    load_pdf,
    create_chunks,
    create_vector_store,
    ask_question
)

st.set_page_config(
    page_title="AI Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Document Q&A System")
st.write("Upload any PDF and ask questions about it.")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    with st.spinner("Processing PDF..."):

        text = load_pdf(pdf_path)

        chunks = create_chunks(text)

        index, chunks = create_vector_store(
            chunks
        )

    st.success("Document Ready!")

    question = st.text_input(
        "Ask a question"
    )

    if question:

        with st.spinner("Thinking..."):

            answer = ask_question(
                question,
                index,
                chunks
            )

        st.subheader("Answer")

        st.write(answer)