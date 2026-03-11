import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load PDF
loader = PyPDFLoader(r"C:\Users\MANOJ\projectss\notes.pdf")
documents = loader.load()

# Split text
text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
texts = text_splitter.split_documents(documents)

# Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

# Store in Chroma DB
db = Chroma.from_documents(texts, embeddings)

# Create retriever
retriever = db.as_retriever(search_kwargs={"k": 1})

# Create prompt
prompt = PromptTemplate.from_template("""Context: {context}
Q: {question}
A:""")

# Create LLM
llm = HuggingFacePipeline.from_model_id(
    model_id="gpt2",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 100,
        "do_sample": False,
        "truncation": True,
        "pad_token_id": 50256
    }
)

# Build chain
def format_docs(docs):
    return " ".join(doc.page_content[:300] for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Ask question
query = input("Ask a question: ")
result = chain.invoke(query)
print("Answer:", result)
