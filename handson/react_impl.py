import os
import json
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def search_flights(origin: str, destination: str, date: str):
    """Search for available flights"""
    return json.dumps({
        "flights": [
            {"flight_id": "AA123", "price": 450, "departure": "10:00 AM"},
            {"flight_id": "UA456", "price": 380, "departure": "2:30 PM"}
        ]
    })

@tool
def check_seats(flight_id: str):
    """Check available seats on a flight"""
    return json.dumps({
        "flight_id": flight_id,
        "available_seats": ["12A", "15C", "23F"],
        "seat_count": 3
    })

@tool
def book_flight(flight_id: str, seat: str, passenger_name: str):
    """Book a flight for a passenger"""
    return json.dumps({
        "booking_id": "BK789",
        "flight_id": flight_id,
        "seat": seat,
        "passenger": passenger_name,
        "status": "reserved"
    })

@tool
def process_payment(booking_id: str, amount: int, card_info: str):
    """Process payment for booking"""
    return json.dumps({
        "transaction_id": "TXN001",
        "booking_id": booking_id,
        "amount": amount,
        "status": "completed"
    })

@tool
def get_flight_info(booking_id: str):
    """Get final flight information"""
    return json.dumps({
        "booking_id": booking_id,
        "flight": "AA123",
        "departure": "10:00 AM",
        "seat": "12A",
        "confirmation": "CONF123"
    })

SYSTEM_PROMPT = """\
You are a plane ticket booking assistant. Given .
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