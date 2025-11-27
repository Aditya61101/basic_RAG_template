import os
from ingestion import text_loader, text_splitter, load_vector_embeddings, store_vector_embeddings, vector_folder_path
from llm_call import chain_retrieval_llm_call

if __name__ == '__main__':
    create_new = input('Do you want to create new embeddings? (y/n): ')
    if not os.path.exists(vector_folder_path) or create_new == 'y':
        doc = text_loader()
        doc_chunks = text_splitter(doc)
        vector_store = store_vector_embeddings(doc_chunks)
    else:
        vector_store = load_vector_embeddings()

    query = input('What do you want to ask? ')
    k = input('How many relevant documents do you want to retrieve? ')

    res = chain_retrieval_llm_call(vector_store, query, int(k))
    print(res)
    # relevant_docs = vector_store.similarity_search(query, k=int(k))

    # print(relevant_docs)