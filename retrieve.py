
def retrieve(question, vector_store, k=4):

    results = vector_store.similarity_search(
        question,
        k=k
    )

    if not results:
        return []

    return results



if __name__ == "__main__":
    from load import load_pdf
    from chunk import split_text
    from embed import build_vector_store

    docs = load_pdf("sample pdf/Bhagavad_Gita_Guide.pdf")
    chunks = split_text(docs)

    store = build_vector_store(chunks)

    question = "How can I control my restless mind?"

    results = retrieve(question, store)

    for i, doc in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(doc.page_content)
        print("Metadata:", doc.metadata)
