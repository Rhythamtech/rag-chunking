import os
from dotenv import load_dotenv
from langchain_cohere import CohereEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

web_loader =  WebBaseLoader(["https://raw.githubusercontent.com/asinghcsu/AgenticRAG-Survey/refs/heads/main/README.md",
                             "https://docs.cohere.com/page/agentic-rag-mixed-data",
                             "https://docs.cohere.com/docs/routing-queries-to-data-sources",
                             "https://docs.cohere.com/docs/generating-parallel-queries"])
docs = web_loader.load()

print("="*10)
print("Doc preview: \n",docs[1].page_content[:100],"....")
print("="*10)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap  = 200,
    length_function = len,
    add_start_index = True,
)
texts = text_splitter.split_documents(docs)

embedder =  CohereEmbeddings(model="embed-v4.0")

vector_storage = QdrantVectorStore.from_documents(
    documents=texts,
    embedding=embedder,
    collection_name = "RAG Docs",
    url=os.environ.get("QDRANT_DB_URL"))

