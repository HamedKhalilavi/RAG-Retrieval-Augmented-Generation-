# ===============================
# 1. Load documents
# ===============================

from llama_index.core import SimpleDirectoryReader

docs = SimpleDirectoryReader(input_dir="data").load_data()
print(f"Loaded documents: {len(docs)}")

for doc in docs:
    doc.text_template = (
        "Metadata:\n{metadata_str}\n"
        "---\n"
        "Content:\n{content}"
    )

    if "page_label" not in doc.excluded_embed_metadata_keys:
        doc.excluded_embed_metadata_keys.append("page_label")

print("\nEnd load data\n" + "-" * 60 + "\n")


# ===============================
# 2. LLM + Ingestion Pipeline
# ===============================

from llama_index.llms.ollama import Ollama
from llama_index.core.extractors import (
    TitleExtractor,
    QuestionsAnsweredExtractor,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline

llm = Ollama(
    model="qwen2.5:14b",
    request_timeout=1200,
)

text_splitter = SentenceSplitter(
    separator=" ",
    chunk_size=1024,
    chunk_overlap=128,
)

title_extractor = TitleExtractor(llm=llm)
qa_extractor = QuestionsAnsweredExtractor(
    llm=llm,
    questions=3,
)

pipeline = IngestionPipeline(
    transformations=[
        text_splitter,
        title_extractor,
        qa_extractor,
    ]
)

nodes = pipeline.run(
    documents=docs,
    in_place=True,
    show_progress=True,
)

import json
import os


qa_data = []

for node in nodes:
    qa_data.append({
        "id": node.id_,
        "text": node.text,
        "qa": node.metadata.get("questions_this_excerpt", [])
    })


os.makedirs("ًًَQA", exist_ok=True)

with open("QA/qa_dataset.json", "w", encoding="utf-8") as f:
    json.dump(qa_data, f, ensure_ascii=False, indent=2)

print("\nEnd QA & Ingestion\n" + "-" * 60 + "\n")


# # ===============================
# # 3. Embedding + Vector Index
# # ===============================

# from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# from llama_index.core import VectorStoreIndex

# embed_model = HuggingFaceEmbedding(
#     model_name="BAAI/bge-small-en-v1.5"
# )

# index = VectorStoreIndex(
#     nodes,
#     embed_model=embed_model,
# )

# query_engine = index.as_query_engine(llm=llm)

# response = query_engine.query(
#     "What is this article about?"
# )

# print(response)
# print("\nEnd first query\n" + "-" * 60 + "\n")


# # ===============================
# # 4. Persist index to disk
# # ===============================

# index.storage_context.persist(persist_dir="vectors")
# print("Index saved to 'vectors/'\n" + "-" * 60 + "\n")


# # ===============================
# # 5. Load index from disk
# # ===============================

# from llama_index.core import StorageContext, load_index_from_storage

# storage_context = StorageContext.from_defaults(
#     persist_dir="vectors"
# )

# index_from_storage = load_index_from_storage(
#     storage_context,
#     embed_model=embed_model,
# )

# print("Index loaded successfully\n" + "-" * 60 + "\n")

# qa_engine = index_from_storage.as_query_engine(llm=llm)

# response = qa_engine.query(
#     "What is this article about?"
# )

# print(response)
# print("\nEnd second query\n" + "-" * 60 + "\n")


# # ===============================
# # 6. ChromaDB Vector Store
# # ===============================

# import chromadb
# from llama_index.vector_stores.chroma import ChromaVectorStore

# chroma_client = chromadb.PersistentClient(
#     path="chroma_db"
# )

# collection = chroma_client.get_or_create_collection(
#     name="Deepseek"
# )

# vector_store = ChromaVectorStore(
#     chroma_collection=collection
# )

# storage_context = StorageContext.from_defaults(
#     vector_store=vector_store
# )

# index_chroma = VectorStoreIndex(
#     nodes,
#     storage_context=storage_context,
#     embed_model=embed_model,
# )

# query_engine = index_chroma.as_query_engine(llm=llm)

# response = query_engine.query(
#     "What is this article about?"
# )

# print(response)
# print("\n" + "-" * 60 + "\n")

# response = query_engine.query(
#     "Just say the main headline of the article."
# )

# print(response)
# print("\nEnd of script\n" + "-" * 60)