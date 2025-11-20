import os 
from uuid import uuid4

import requests 

import rich 
from rich.markdown import Markdown

from langchain.agents import create_agent
from langchain.messages import HumanMessage 
from langgraph.checkpoint.memory import InMemorySaver

from plant_rag import plant_rag


def get_order_status(order_number: int) -> dict:
    """Return the order details and status for the given order number
    returns a dictionary with the products ordered, the price and quantity of each, order date, 
    and order status, for example, processing, shipped, returned etc. 
    If the order has been delivered, the delivery date will be included. 
    If there is an error getting the order details and status, 
    a dictionary with one key 'error' and an error message will be returned. 
    """

    ORDER_STATUS_KEY = os.environ['ORDER_STATUS_KEY']  # Read from an environment variable 
    url = f'https://mock-order-status.uc.r.appspot.com/orders/status/{order_number}?API_KEY={ORDER_STATUS_KEY}'
    print(url)
    resp = requests.get(url)
    if resp.status_code == 403:
        return {'error': 'Missing or incorrect API key'}
    elif resp.status_code != 200:
        return {'error': 'Error calling order status API'}
    else:
        return resp.json()


def search_plants(query: dict) -> list:
    """ Provide a dictionary of query parameters. min_price, max_price, and care_level
    care level can be easy, medium or hard. Can have multiple levels, separated by ;
    Returns a list of matching plants """
    print('CALLING SEARCH PLANTS', query)

    url = 'https://strong-province-113523.appspot.com/search'
    
    resp = requests.get(url, query)
    if resp.status_code != 200:
        print(resp)
        return ['Error calling Plant search API']
    else:
        return resp.json()
    
    
def search_plant_by_name(name: str) -> list:
    """ searches for plants that match a given name. will make partial matches. """

    url = 'https://strong-province-113523.appspot.com/name_search'
    
    query = {'name': name}
    resp = requests.get(url, query)
    if resp.status_code != 200:
        return ['Error calling API']
    else:
        return resp.json()


agent = create_agent(
    model='gemini-2.5-flash',
    tools=[get_order_status, search_plants, search_plant_by_name, plant_rag],
    system_prompt="""You are a friendly, helpful assistant for a houseplant store. 
    You can help users choose houseplants, and look up the status of orders they have placed.
    You can tell them more about the plants we sell by looking up the details using plant_rag.
    Don't generate any information that isn't in the database. 
    If the user asks about other types of plants, or anything not-plant related, don't answer, remind them what you can do. 
    Don't return any technical information in your responses""",
    checkpointer=InMemorySaver())


# out = agent.invoke(
#     {'messages': [{ 'role': 'user', 'content': 'where are my plants for order id 233?'}]}
# )


# human_message = HumanMessage('I would like a very cheap plant that is easy to take care of')

# create a unique, hard (impossible?) to guess conversation ID for each conversation
thread_id = uuid4()

config = {'configurable': {'thread_id': thread_id}}

print('Hello! How can I help you?')
while True:
    message = input('> ')
    if not message:
        break
    human_message = HumanMessage(message)
    response = agent.invoke(
        {'messages': [human_message]}, 
        config=config)
    
    messages = response['messages']
    for message in messages:
        # print(message.type)
        # print(message.content)
        print(message.pretty_print())






