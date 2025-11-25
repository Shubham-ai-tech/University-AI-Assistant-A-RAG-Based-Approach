import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# CHANGED: We now look in the CURRENT folder (".") instead of "university_docs"
DATA_PATH = "." 
DB_FAISS_PATH = "vectorstore"

def create_vector_db():
    print("🔍 Looking for PDF files in the main folder...")
    
    # 1. Load only PDF files from the current directory
    # This ignores your python scripts and only reads the PDF you downloaded
    loader = DirectoryLoader(DATA_PATH, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    
    if not documents:
        print("❌ No PDF files found! Make sure 'UG_Ordinance_BoG_2025.pdf' is in the same folder as this script.")
        return

    print(f"✅ Found {len(documents)} pages of data.")

    # 2. Split Text into Chunks
    print("⚙️  Processing text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    # 3. Create Embeddings
    print("🧠 Creating embeddings (this happens on your CPU, please wait)...")
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs={'device': 'cpu'})

    # 4. Create and Save Vector Database
    db = FAISS.from_documents(texts, embeddings)
    db.save_local(DB_FAISS_PATH)
    print(f"🎉 Success! Database saved to '{DB_FAISS_PATH}' folder.")

if __name__ == "__main__":
    create_vector_db()