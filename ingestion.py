import os, faiss
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter

load_dotenv()

vector_folder_path = 'vector_store'

def load_vector_embeddings():
    print('inside load_vector_embeddings')
    try:
        embeddings = create_embeddings()
        vector_store = FAISS.load_local(vector_folder_path, embeddings, allow_dangerous_deserialization=True)
        print('loading existing vector_embeddings done')
    except Exception as e:
        print('loading existing vector_embeddings failed', e)
        return None
    return vector_store

def store_vector_embeddings(doc_chunks):
    print('inside store_vector_embeddings')
    try:
        embeddings = create_embeddings()
        dimensions = len(embeddings.embed_query("test"))
        index = faiss.IndexFlatL2(dimensions)
        vector_store = FAISS(
            embedding_function=embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={}
        )
        vector_store.add_documents(documents=doc_chunks)
        vector_store.save_local(vector_folder_path)
        print('store_vector_embeddings done')
        return vector_store
    except Exception as e:
        print('store_vector_embeddings failed', e)
        return None

def create_embeddings():
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv('OPENAI_API_KEY'))
    return embeddings

def text_splitter(doc):
    print('inside text_splitter')
    splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    doc_chunks = splitter.split_documents(doc)
    print('text_splitter done')
    return doc_chunks

def text_loader():
    print('inside text_loader')
    file_name = 'docker_cheatsheet.txt'
    if file_name.split('.')[1] == 'pdf':
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(file_name)
    else:
        loader = TextLoader(file_name)
    document = loader.load()
    print('text loading done')
    return document