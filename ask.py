import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are a helpful Bhagavad Gita wisdom assistant.

User Question:
{question}

Retrieved Bhagavad Gita Context:
{context}

Instructions:
1. Answer according to the retrieved context only.
2. Understand the user's actual problem.
3. Explain the relevant teaching in simple English.
4. Give practical advice related to the user's situation.
5. Mention chapter and verse only if explicitly available in context.
6. Never invent Bhagavad Gita verses or quotations.
7. If the context does not contain enough information,
   honestly say that the available guide does not cover it.

Use this response format:

Relevant Teaching:
Bhagavad Gita Reference:
Simple Explanation:
Practical Life Lesson:
""")

def generate_answer(question, retrieved_docs):

    if not retrieved_docs:
        return "Sorry, I couldn't find relevant information in the available Bhagavad Gita guide."

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    chain = prompt | llm

    response = chain.invoke({
        "question": question,
        "context": context
    })

    return response.content
