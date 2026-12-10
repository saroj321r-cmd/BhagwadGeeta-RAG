import os
import time
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


load_dotenv()


def build_vector_store(chunks):

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    vector_store = InMemoryVectorStore(embeddings)

    batch_size = 10

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i + batch_size]

        vector_store.add_documents(batch)

        print(f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

        if i + batch_size < len(chunks):
            time.sleep(60)

    print("Vector store created successfully!")

    return vector_store


if __name__ == "__main__":
    from load import load_pdf
    from chunk import split_text

    docs = load_pdf("sample pdf/Bhagavad_Gita_Guide.pdf")
    chunks = split_text(docs)

    store = build_vector_store(chunks)

    print("\nEmbedding test:")
    results = store.similarity_search("How can I control my restless mind?", k=2)

    for result in results:
        print("\nRetrieved:", result.page_content)
        print("Metadata:", result.metadata)
