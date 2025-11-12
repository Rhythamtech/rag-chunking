import os
from dotenv import load_dotenv
from langchain_cohere import CohereEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

web_loader =  WebBaseLoader(["https://raw.githubusercontent.com/asinghcsu/AgenticRAG-Survey/refs/heads/main/README.md",
                             "https://docs.cohere.com/page/agentic-rag-mixed-data",
                             "https://docs.cohere.com/docs/routing-queries-to-data-sources",
                             "https://docs.cohere.com/docs/generating-parallel-queries"])
docs = web_loader.load()

sentence_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap  = 200,)
texts = sentence_splitter.split_documents(docs)
embedder = CohereEmbeddings(model="embed-english-light-v3.0")

vector_storage = QdrantVectorStore.from_documents(
    documents=texts,
    embedding=embedder,
    collection_name = "RAG Sentence Docs",
    url=os.environ.get("QDRANT_DB_URL"))

