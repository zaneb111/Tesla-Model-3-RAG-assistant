import os
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

PDF_PATH = "data/model3_manual.pdf"
CHROMA_DIR = "chroma_db"

# 1. Load PDF
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print("no of pages", len(pages))

# 2. Drop front matter (cover + TOC pages)
pages = pages[4:]
print("no of pages after trimming front matter", len(pages))

# 3. Chunk
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=100
)
chunks = splitter.split_documents(pages)
print("no of chunks", len(chunks))

# 4. Wipe any old vector store to avoid duplicate ingestion
if os.path.exists(CHROMA_DIR):
    print(f"Removing existing '{CHROMA_DIR}' to avoid duplicate ingestion...")
    shutil.rmtree(CHROMA_DIR)

# 5. Embed + store in Chroma
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR
)
print("vector store created successfully")
print(f"Stored {len(chunks)} chunks in Chroma DB at '{CHROMA_DIR}'")

# 6. Quick retrieval sanity check
query = "how do I enable autopark?"
results = vector_store.similarity_search(query, k=3)

print("=" * 50)
print("RETRIEVAL TEST")
print("=" * 50)
print(f"Query: '{query}'")
print(f"Found {len(results)} relevant chunks:")
for i, doc in enumerate(results, 1):
    print("─" * 50)
    print(f"Result {i}:")
    print(f"  Page: {doc.metadata.get('page_label')}")
    print(f"  Content preview: {doc.page_content[:300]}...")
print("=" * 50)