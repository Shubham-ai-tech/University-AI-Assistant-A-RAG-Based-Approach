import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv

# 1. Load the .env file
load_dotenv()

# 2. Check Key
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("❌ ERROR: Google API Key is missing in .env file")

DB_FAISS_PATH = 'vectorstore'

def load_llm_chain():
    # Load Vector DB
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                                       model_kwargs={'device': 'cpu'})
    db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    
    # Load Gemini
    # FIX: Updated to use the model explicitly available to your key
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.0-flash", 
        google_api_key=api_key,
        temperature=0.3
    )

    # Define Prompt
    template = """
    You are a helpful AI assistant for IIT Roorkee students. 
    Answer the question based ONLY on the following context:
    
    {context}
    
    Question: {input}
    
    Helpful Answer:
    """
    prompt = PromptTemplate.from_template(template)

    # Create Chain
    retriever = db.as_retriever(search_kwargs={'k': 3})
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# Initialize bot
try:
    qa_bot = load_llm_chain()
except Exception as e:
    print(f"❌ Error initializing bot: {e}")
    qa_bot = None

def get_answer(query):
    if not qa_bot:
        return "Error: Bot failed to initialize. Check terminal for details.", []
        
    response = qa_bot.invoke({"input": query})
    source_documents = response.get("context", [])
    sources = list(set([os.path.basename(doc.metadata.get('source', '')) for doc in source_documents]))
    
    return response["answer"], sources