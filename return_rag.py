
import os 

from langchain_chroma import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool 

# Need a GOOGLE_API_KEY environment variable (won't find GEMINI_API_KEY)
# Your Google API key should have billing enabled. 

refund_policy_document = os.path.join('policy_documents', 'return_policy_document.md')

def create_retriever():

    with open(refund_policy_document) as file:
        policy_document = file.read()

    headers_to_split_on = [('#', 'Header 1'), ('##', 'Header 2')]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)

    documents = markdown_splitter.split_text(policy_document)


    gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    vector_store = Chroma.from_documents(
        documents=documents,  # IDs added automatically 
        embedding=gemini_embeddings,
        persist_directory='./policy_embeddings'
        )
    
    # query = 'my plant was dead when it arrived'
    # print('MMR results:')
    # results = vector_store.max_marginal_relevance_search(query, k=2)
    # for res in results:
    #     print(f"{res.page_content}\n")

    # print('Similarity results:')
    # results = vector_store.similarity_search(query, k=2)
    # for res in results:
    #     print(f"{res.page_content}\n")

    retriever = vector_store.as_retriever(search_type='mmr', search_kwargs={'k': 3, 'fetch_k': 10}) 
    return retriever


def create_rag_chain(retriever):

    rag_prompt = PromptTemplate(
        template="""Answer the customer's question using only the context provided.
        Reply 'I don't know' if the context can't be used to answer the customer's question.
        
        Use this context to answer the question:
        {context}

        Customer question:
        {question}

        Response:
        """,
        input_variables=['question', 'context']
    )

    llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0.5)

    plant_rag_chain = (
        {'context': retriever, 'question': RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return plant_rag_chain


@tool 
def return_rag(query):
    """ Answer customer questions about returns and refunds. """
    return refund_rag_chain.invoke(query)


retriever = create_retriever()
refund_rag_chain = create_rag_chain(retriever)

if __name__ == '__main__':
    print('return RAG')
    # query = 'what is an easy plant for a sunny window'
    # query = 'how big is an elephant?'
    # query = 'are hoyas hard to look after'
    # query = 'does a hoya plants like humidity'
    # print('Query:', query)
    # rag_result = plant_rag.invoke(query)
    # print('Rag result:', rag_result)
    

