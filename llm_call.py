from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS

def chain_retrieval_llm_call(vector_store:FAISS, query:str, k:int=2):
    llm = ChatOpenAI()
    retrieval_qa_chat_prompt = hub.pull('langchain-ai/retrieval-qa-chat')
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)

    retrieval_chain = create_retrieval_chain(
        retriever=vector_store.as_retriever(search_kwargs ={"k":k}),
        combine_docs_chain=combine_docs_chain
    )
    response = retrieval_chain.invoke(input={'input':query})
    print(f"{response}\n\n")
    res_dict = {
        'input':response['input'],
        'output': response['answer']
    }
    return res_dict

# custom retrieval: 'format_docs' will be a custom function which will convert document object to string through concatenation
    # rag_chain = (
    #     {'context': vector_store.as_retriever() | format_docs, 'input': RunnablePassThrough()} | retrieval_qa_chat_prompt | llm
    # )
    # rag_chain.invoke(query)