from llama_index.core import SimpleDirectoryReader

docs=SimpleDirectoryReader(input_dir='data').load_data()
print(len(docs))


for doc in docs:
    doc.text_template="Metadata:\n{metadata_str}\n---\ncontent:\n{content}"
    if "page_lable" not in doc.excluded_embed_metadata_keys:
        
     doc.excluded_embed_metadata_keys.append("page_label")
    4
print('\nend_load data\n\n'+'-'*60+'\n')




from  llama_index.llms.ollama import Ollama
from  llama_index.core.extractors import TitleExtractor,QuestionsAnsweredExtractor   
from  llama_index.core.node_parser import SentenceSplitter
from  llama_index.core.ingestion import IngestionPipeline  
    
    
    
llm_transformations=Ollama(model="qwen2.5:7b",request_timeout=len(docs)*1200)

text_splitter=SentenceSplitter(separator=" ",chunk_size=1024,chunk_overlap=128)
title_extrator=TitleExtractor(llm=llm_transformations, nodes=5)
qa_extractor=QuestionsAnsweredExtractor(llm=llm_transformations, questions=3)

pipline=IngestionPipeline(
    transformations=[text_splitter, title_extrator, qa_extractor]    
)
nodes=pipline.run(documents=docs, in_place=True, show_progress=True)

print('\nend_QA\n\n'+'-'*60+'\n')


from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex

hf_embeddings=HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
index=VectorStoreIndex(nodes, embed_model=hf_embeddings)

llm_querying=Ollama(model="qwen2.5:7b",request_timeout=len(docs)*1200)
query_engine=index.as_query_engine(llm=llm_querying)

response=query_engine.query("what is this article about?")
print(response,'\n')

print("\nEnd of script \n\n"+"-"*60+'\n')

index.storage_context.persist(persist_dir="vectors")
print("Index successfully saved to 'vectors/'\n\n"+"-"60)

from llama_index.core import StorageContext,load_index_from_storage

storage_context=StorageContext.from_defaults(persist_dir="vectors")
index_from_storage=load_index_from_storage(storage_context, embed_model=hf_embeddings)
print("\n"+"Index load successfully\n"+"-"*60+"\n")



qa=index_from_storage.as_query_engine(llm=llm_querying)
response=qa.aquery("what is this article aboat?")
print("\n"+"End_Response:","\n"+"-"*60+"\n")


import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
db=chromadb.PersistentClient(path="chroma_db")
chroma_collection=db.get_or_create_collection("Deepseek")
vector_store=ChromaVectorStore(chroma_collection=chroma_collection)

storage_context=StorageContext.from_defaults(vector_store=vector_store)
index=VectorStoreIndex(nodes, storage_context=storage_context, embed_model=hf_embeddings)
query_engine=index.as_query_engine(llm=llm_querying)
response=query_engine.aquery("what is this article about?")
print(response,"\n"+"-"*60+"\n")


response=query_engine.aquery("Just say the main headline of the article.")
print(response,"\n"+"-"*60+"\n")


