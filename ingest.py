import os
from langchain.vectorstores import Chroma
from langchain.embeddings import CohereEmbeddings


COHERE_API_KEY = "xwPJaIwfxeLaMvow4oVypOUvWjsNAFWUzosSd4Tq"
DATA_DIR = "downloaded_content"

embeddings = CohereEmbeddings(cohere_api_key=COHERE_API_KEY)
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

def extract_text_from_file(filepath):
    ext = filepath.rsplit('.', 1)[-1].lower()
    try:
        if ext == 'txt':
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        elif ext == 'pdf':
            import PyPDF2
            text = ""
            with open(filepath, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        elif ext == 'docx':
            from docx import Document as DocxDocument
            doc = DocxDocument(filepath)
            return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e:
        print(f"Error extracting {filepath}: {e}")
    return ""

docs_indexed = 0
for root, dirs, files in os.walk(DATA_DIR):
    for filename in files:
        if filename.lower().endswith(('.txt', '.pdf', '.docx')):
            filepath = os.path.join(root, filename)
            text = extract_text_from_file(filepath)
            if text and text.strip():
                vectorstore.add_texts([text], metadatas=[{"source": filepath}])
                docs_indexed += 1
                print(f"Indexed: {filepath}")

print(f"Done! Total documents indexed: {docs_indexed}")