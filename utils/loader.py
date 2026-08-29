from langchain_community.document_loaders import PyPDFLoader

import tempfile
import os


def load_multiple_pdfs(uploaded_files):

    documents = []

    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name

        try:
            loader = PyPDFLoader(temp_path)

            docs = loader.load()

            documents.extend(docs)

        finally:
            try:
                os.remove(temp_path)
            except PermissionError:
                pass

    return documents