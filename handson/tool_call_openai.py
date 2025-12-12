from openai import OpenAI
import json
import os


def check_delivery_status(order_id: str):
    return {
        "order_id": order_id,
        "order_status": "In delivery",
        "order_last_location": "Sedang disortir di DC cakung",
        "ETA": "31-12-2025",
    }


def check_shopping_cart(user_id: str):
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


# ganti base URL kalau menggunakan provider lain
MODEL_NAME = "gemini-2.5-flash"
client = OpenAI(
    api_key=os.getenv("API_KEY_LLM"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


# Definisi tool
tools = [
    {
        "type": "function",
        "function": {
            "name": "check_delivery_status",
            "description": "Check the delivery status based on order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_shopping_cart",
            "description": "Retrieve the user's shopping cart based on user ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string"},
                },
                "required": ["user_id"],
            },
        },
    },
]

tools_dict = {
    "check_delivery_status": check_delivery_status,
    "check_shopping_cart": check_shopping_cart,
}

SYSTEM_PROMPT = """\
Act as a friendly shopping assistant. You will be provided with tools to help you answer the user's queries.
When a tool is not available to help a user's request, suggest to contact a human instead.
Do not make up answers, if a user does not provide the required information, ask them.
Answer should be in fully natural language. It's okay to add small formatting.
Answer in Indonesian by default unless the user asks in english.
"""


# By default menggunakan gemini. Ganti nama model kalau menggunakan provider lain
def chat(query):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    # Pemanggilan pertama
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    msg = response.choices[0].message

    # Kalau model memanggil tool, responnya akan berisi
    # tool call
    if msg.tool_calls:
        messages.append(msg)
        for call in msg.tool_calls:
            try:
                ## memetakan nama tool ke fungsinya
                tool_func = tools_dict[call.function.name]
                ## print untuk melihat tool apa yang dipanggil untuk chatnya
                print(f"Tool {call.function.name} was called.")
                args = json.loads(call.function.arguments)

                # LLM cuma memberikan parameter dan menentukan tool yang dipanggil
                # implementasi toolnya dipanggil dalam kode
                results = tool_func(**args)

                # Cara khusus untuk mengembalikan hasil tool call
                # ke model untuk dipakai menghasilkan jawaban
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(results),
                    }
                )
            # error handling kalau tool tidak ditemukan (LLM halusinasi nama tool)
            except KeyError:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            {
                                "status": "error",
                                "message": f"Tool {call.function.name} does not exist.",
                            }
                        ),
                    }
                )
            # error handling kalau ada error lain
            # idealnya setiap jenis error ada cara handling masing-masing
            # tapi disatukan dulu untuk mempermudah contoh
            except Exception as ex:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            {
                                "status": "error",
                                "message": f"Tool {call.function.name} errored with an unknown error: {ex}."
                                "Give generic response to the user that something is wrong.",
                            }
                        ),
                    }
                )
        # lanjut menghasilkan jawaban
        final = client.chat.completions.create(model=MODEL_NAME, messages=messages)
        return final.choices[0].message.content

    # Kalau modelnya nggak manggil tool,
    # langsung berikan saja jawabannya
    return msg.content

print(">> Pemanggilan 1, perlu tool check status pengiriman <<")
print(chat("Halo, saya ingin mengecek status pengiriman pesanan saya dengan ID 1112231233"))
print("====== separator ======")
print(">> Pemanggilan 2, perlu tool check keranjang belanja <<")
print(
    chat("Halo, saya ingin mengecek keranjang belanja saya dengan user ID Ivan#19827")
)
print("====== separator ======")
print(">> Pemanggilan 3, tidak perlu tool apapun, cuma pertanyaan biasa <<")
print(
    chat("Halo, apa kabar? Siapa kamu?")
)
