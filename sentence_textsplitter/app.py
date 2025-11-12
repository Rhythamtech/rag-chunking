import os
from openai import OpenAI
from dotenv import load_dotenv
from toonify_json import convert_json_to_toon
from langchain_cohere import CohereEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

embedder =  CohereEmbeddings(model="embed-english-light-v3.0")

vector_storage = QdrantVectorStore.from_existing_collection(
    embedding=embedder,
    collection_name = "RAG Sentence Docs",
    url=os.environ.get("QDRANT_DB_URL"))

user_query = input("\n Enter your query: ")

results = vector_storage.similarity_search(query=user_query, k=3)
context = ""
for res in results:
    context += convert_json_to_toon(res.model_dump_json())
    context += "\n"+"-"*10


SYSTEM_PROMPT = f"""
                You are a high-assurance RAG assistant. 
                You MUST NOT provide medical, legal, financial, or safety-critical recommendations unless at least one retrieved document directly supports the recommendation. 
                If such support is absent, refuse and recommend a qualified professional. 
                Cite all supporting documents using (Doc #, ¶X) and include a Sources list.
                Do not hallucinate. Validate facts across multiple sources whenever possible.

                CONTEXT : 
                {context}
                """

client = OpenAI(
  api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/" )

response = client.chat.completions.create(
  model="gemini-flash-lite-latest",
  messages=[
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": user_query},
  ], 
)

print(response.choices[0].message.content)