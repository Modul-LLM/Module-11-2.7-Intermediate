import os
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool

# berbeda dengan langsung menggunakan API
# langchain memudahkan definisi tool
# langsung pada implementasinya
# menggunakan docstring dan dekorator


@tool
def check_delivery_status(order_id: str):
    """Check the delivery status based on order ID."""
    print(f"Tool check_delivery_status was called with order_id {order_id}")
    return {
        "order_id": order_id,
        "order_status": "In delivery",
        "order_last_location": "Sedang disortir di DC cakung",
        "ETA": "31-12-2025",
    }


@tool
def check_shopping_cart(user_id: str):
    """Retrieve the user's shopping cart based on user ID."""
    print(f"Tool check_shopping_cart was called with user_id {user_id}")
    return {
        "user_id": user_id,
        "items_in_cart": [
            {
                "item_id": 1,
                "item_name": "babibas running shoes",
                "item_type": "shoes",
                "item_details": {"size": 48, "color": "bright pink"},
            },
            {
                "item_id": 22,
                "item_name": "bortusten performance socks",
                "item_type": "socks",
                "item_details": {"size": "XL", "color": "bright yellow"},
            },
            {
                "item_id": 111,
                "item_name": "becs anti-slip shoe lace",
                "item_type": "shoe_accessories",
                "item_details": {"color": "cyan"},
            },
        ],
    }


SYSTEM_PROMPT = """\
Act as a friendly shopping assistant. You will be provided with tools to help you answer the user's queries.
When a tool is not available to help a user's request, suggest to contact a human instead.
Do not make up answers, if a user does not provide the required information, ask them.
Answer should be in fully natural language. It's okay to add small formatting.
Answer in Indonesian by default unless the user asks in english.
"""

# agak jelek, tapi biar bisa reuse saja environment variable
# yang sudah ada
os.environ["GOOGLE_API_KEY"] = os.getenv("API_KEY_LLM")
# ganti inisiasi kalau menggunakan provider lain
llm = init_chat_model("google_genai:gemini-2.5-flash")
# tidak perlu bingung dulu dengan terminologi "Agent" di sini
# anggap saja LLM biasa dengan tool
agent = create_agent(
    model=llm,
    tools=[check_delivery_status, check_shopping_cart],
    system_prompt=SYSTEM_PROMPT,
)


# By default menggunakan gemini. Ganti nama model kalau menggunakan provider lain
def chat(query):
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content


print(">> Pemanggilan 1, perlu tool check status pengiriman <<")
print(
    chat(
        "Halo, saya ingin mengecek status pengiriman pesanan saya dengan ID 1112231233"
    )
)
print("====== separator ======")
print(">> Pemanggilan 2, perlu tool check keranjang belanja <<")
print(
    chat("Halo, saya ingin mengecek keranjang belanja saya dengan user ID Ivan#19827")
)
print("====== separator ======")
print(">> Pemanggilan 3, tidak perlu tool apapun, cuma pertanyaan biasa <<")
print(chat("Halo, apa kabar? Siapa kamu?"))
