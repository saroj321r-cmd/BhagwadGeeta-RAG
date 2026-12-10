from load import load_pdf
from chunk import split_text
from embed import build_vector_store
from retrieve import retrieve
from ask import generate_answer


PDF_PATH = "sample pdf/Bhagavad_Gita_Guide.pdf"


def main():

    print("\n🙏 Welcome to Bhagavad Gita AI Assistant!")
    print("Loading Bhagavad Gita knowledge base...\n")

    # Step 1: Load PDF
    documents = load_pdf(PDF_PATH)

    # Step 2: Split into chunks
    chunks = split_text(documents)

    # Step 3: Create embeddings and vector store
    vector_store = build_vector_store(chunks)

    print("\n✅ Bhagavad Gita AI Assistant is ready!")
    print("\nYou can ask questions about your life, problems,")
    print("career, fear, overthinking, relationships, etc.")
    print("Type 'exit' to quit.\n")

    # Step 4: Continuous user interaction
    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("\n🙏 Thank you for using Bhagavad Gita AI Assistant!")
            break

        if not question:
            print("Please enter a question.")
            continue

        # Step 5: Retrieve relevant context
        retrieved_docs = retrieve(question, vector_store, k=4)

        # Step 6: Generate answer using Gemini
        answer = generate_answer(question, retrieved_docs)

        print("\nKrishna's Wisdom:")
        print("-" * 50)
        print(answer)
        print("-" * 50)


if __name__ == "__main__":
    main()
