from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    return chunks


if __name__ == "__main__":
    from load import load_pdf

    docs = load_pdf("sample pdf/Bhagavad_Gita_Guide.pdf")
    chunks = split_text(docs)

    print("\nFirst chunk:\n")
    print(chunks[0].page_content)

    print("\nFirst chunk metadata:")
    print(chunks[0].metadata)
