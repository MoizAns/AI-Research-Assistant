from langchain_core.prompts import PromptTemplate

template = """
You are an AI Research Assistant.
Answer ONLY from provided context.
If the answer is not present in the documents, 
say:
"I couldn't find that information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""

prompt = PromptTemplate(
    template = template,
    input_variables=["context", "question"]
)