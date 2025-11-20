import json 
import os 

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool 

# Need a GOOGLE_API_KEY environment variable (won't find GEMINI_API_KEY)
# Your Google API key should have billing enabled. 

plant_database_file = os.path.join('plant_database', 'plants.json')

def create_retriever():

    def plant_json_to_text(plant):

        return f"""
        Plant name: {plant['name']} 
        Description: {plant['description']} 
        Scientific name: {plant['scientific_name']}
        Care, light levels: {plant['care']['light']}
        Care, water needs: {plant['care']['water']}
        Care, soil: {plant['care']['soil']}
        Care, prefered temperature and humidity: {plant['care']['temperature_and_humidity']}
        Care, tips: {plant['care']['tips']}
        """

    data = json.load(open(plant_database_file))

    texts = [plant_json_to_text(plant) for plant in data]
    ids = [ plant['id'] for plant in data]

    documents = [Document(page_content=text, id=id) for text, id in zip(texts, ids)]

    gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    vector_store = Chroma.from_documents(
        documents=documents, 
        embedding=gemini_embeddings,
        persist_directory='./plant_embeddings'
        )
    
    # query = 'What is a good plant for a sunny window?'
    # print('MMR results:')
    # results = vector_store.max_marginal_relevance_search(query, k=2)
    # for res in results:
    #     print(f"{res.page_content}\n")


    # print('Similarity results:')
    # results = vector_store.similarity_search(query, k=2)
    # for res in results:
    #     print(f"{res.page_content}\n")

    retriever = vector_store.as_retriever(search_type='mmr', search_kwargs={'k': 5, 'fetch_k': 15}) 
    return retriever


def create_rag_chain(retriever):

    rag_prompt = PromptTemplate(
        template="""Answer the customer's question using the context provided.
        Reply 'I don't know' if the context can't be used to answer the customer's question
        If the context doesn't directly answer the question, reply with whatever you do know that may be related to the question.
        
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
def plant_rag(query):
    """ Answer general questions about plant care and plant attributes for plants we sell.
    And, find plants that match customer requirements, for example, care levels, size, 
    amount of sun or light, water requirements, etc. """

    return plant_rag_chain.invoke(query)


retriever = create_retriever()
plant_rag_chain = create_rag_chain(retriever)

if __name__ == '__main__':
    # query = 'what is an easy plant for a sunny window'
    # query = 'how big is an elephant?'
    # query = 'are hoyas hard to look after'
    query = 'does a hoya plants like humidity'
    print('Query:', query)
    rag_result = plant_rag.invoke(query)
    print('Rag result:', rag_result)

