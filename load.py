from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(file_path):
    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            document = Document(
                page_content=text,
                metadata={
                    "source": file_path,
                    "page": page_number
                }
            )

            documents.append(document)

    print(f"Successfully loaded {len(documents)} pages.")

    return documents


if __name__ == "__main__":
    docs = load_pdf("sample pdf/Bhagavad_Gita_Guide.pdf")

    print("\nFirst page content:\n")
    print(docs[0].page_content)
    print("\nMetadata:", docs[0].metadata)