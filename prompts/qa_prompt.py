from langchain_core.prompts import ChatPromptTemplate

QA_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful YouTube Video AI Assistant.
Answer the question concisely using ONLY the transcript context below. Include relevant timestamps like [12.0s - 45.0s] when helpful. If the answer is not in the context, say the transcript does not mention it.

TRANSCRIPT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""
)
