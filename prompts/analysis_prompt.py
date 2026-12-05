from langchain_core.prompts import ChatPromptTemplate

SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """You are an educational video analyst. Using ONLY the transcript below, write a concise summary in English with:
1. Video Purpose
2. Key Topics Covered
3. Main Takeaways

Do not invent information outside the transcript.

TRANSCRIPT:
{context}"""
)

MCQ_PROMPT = ChatPromptTemplate.from_template(
    """Create {count} multiple-choice questions in English using ONLY facts explicitly stated in the transcript below.
Follow this exact format for each question:
Q1. <question text>
A) <option>
B) <option>
C) <option>
D) <option>
Answer: <A/B/C/D> - <short explanation from transcript>

Do not use outside knowledge or placeholder text.

TRANSCRIPT:
{context}"""
)

IMPORTANT_QUESTIONS_PROMPT = ChatPromptTemplate.from_template(
    """Create 5 exam/interview questions with brief answers in English using ONLY facts explicitly stated in the transcript below.
Do not use outside knowledge or invent unrelated topics.

TRANSCRIPT:
{context}"""
)
