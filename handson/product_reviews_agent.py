import json
import os
from typing import List, Optional, TypedDict

import requests
from jinja2 import Template
from json_repair import repair_json
from langchain_google_genai import ChatGoogleGenerativeAI  # kalau pakai gemini
from langchain_openai import (
    ChatOpenAI,
)  # kalau pakai deployment LLM lokal yang APInya kompatibel format openai
from langgraph.graph import END, StateGraph
from tavily import TavilyClient

serper_api_key = os.environ.get("SERPER_API_KEY")
tavily_api_key = os.environ.get("TAVILY_API_KEY")
if not serper_api_key:
    raise ValueError("SERPER_API_KEY environment variable not set")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY environment variable not set")

tavily_client = TavilyClient(api_key=tavily_api_key)

MAX_ITERATION = 3

# untuk deployment lokal dengan server yang kompatibel dengan format OpenAI
# llm = ChatOpenAI(
#     # pakai yang ada di lokal anda
#     name="qwen3-4b:latest",
#     # sesuaikan dengan opsi self-hosting yang dipakai
#     base_url="http://localhost:8080/v1",
#     # deployment lokal tidak perlu api key, diisi sembarang asal tidak kosong juga tidak apa apa
#     api_key="1234567789",
# )

# untuk menggunakan gemini
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=os.getenv("API_KEY_LLM"))


class AgentState(TypedDict):
    product_name: str
    search_queries: List[str]
    used_queries: List[str]
    raw_search_results: List[dict]
    extracted_content: List[dict]
    extracted_reviews: Optional[dict]
    bias_assessment: Optional[dict]
    better_sources: List[str]
    validator_feedback: Optional[str]
    iteration_count: int
    final_report: Optional[str]
    max_total_extracts: int
    is_sufficient: bool


# wrapper untuk memanggil API Serper
def serper_search(query: str, api_key: str) -> List[dict]:
    """Execute a search using Serper API"""
    url = "https://google.serper.dev/search"

    payload = json.dumps({"q": query, "num": 10})

    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}

    try:
        response = requests.post(url, headers=headers, data=payload, timeout=10)
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("organic", []):
            results.append(
                {
                    "query": query,
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                    "link": item.get("link", ""),
                }
            )

        return results
    except Exception as e:
        print(f"Serper search error for query '{query}': {e}")
        return []


GENERATE_QUERIES_PROMPT = Template("""Generate 3 diverse search queries to find reviews for: {{product_name}}

Include queries that target:
1. General review sites and Reddit discussions
2. YouTube video reviews
3. Specialized review platforms (e.g., TrustPilot, G2, Amazon, etc.)

Return ONLY a JSON array of query strings, nothing else.
Example: ["product name reddit reviews", "product name youtube review", "product name trustpilot"]""")

GENERATE_QUERIES_PROMPT_WITH_FEEDBACK = Template("""Generate 2-3 NEW search queries for: {{product_name}}

Previous feedback: {{feedback}}
Previous reasoning: {{reasoning}}

Focus on addressing the gaps mentioned in the feedback. Target specific platforms or aspects that were missing.

Return ONLY a JSON array of query strings, nothing else.
Example: ["product name detailed review site:youtube.com", "product name pros and cons 2024"]""")


# node pertama, generate query untuk melakukan searching
# dibuat bercabang, karena bisa jadi searching dilakukan
# pada iterasi kedua dimana ada feedback dari validator
# soal apa yang kurang
def generate_search_queries(state: AgentState) -> AgentState:
    product_name = state["product_name"]
    feedback = state.get("validator_feedback", "")
    iteration = state.get("iteration_count", 0)
    reasoning = state.get("reasoning", "")

    # ada dua template yang dipakai
    # satu dengan feedback, satu tanpa feedback
    
    # iterasi pertama, jelas tidak ada feedback maupun reasoning
    if iteration == 0:
        prompt = GENERATE_QUERIES_PROMPT.render(product_name=product_name)
    else:
        prompt = GENERATE_QUERIES_PROMPT_WITH_FEEDBACK.render(
            product_name=product_name, feedback=feedback, reasoning=reasoning
        )

    response = llm.invoke(prompt)

    # logika parsing
    # kalau LLM yang digunakan mendukung JSON mode,
    # sebaiknya pakai JSON mode saja
    # silahkan eksplorasi sendiri mengenai
    # cara menggunakan JSON mode pada integrasi langchain
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        queries = json.loads(repair_json(content))
        print(f"Query (iterasi {iteration}): {queries}")

        state["search_queries"] = queries
        return state
    # mekanisme fallback
    # kalau gagal parsing, pakai query yang sudah ditentukan aja
    # harusnya untuk mencari review 3 ini paling aman
    except json.JSONDecodeError as e:
        print(
            f"Gagal parsing query hasil generate, pakai nilai default. Pesan error: {e}"
        )
        state["search_queries"] = [
            f"{product_name} reviews",
            f"{product_name} reddit",
            f"{product_name} youtube review",
        ]
        return state


# node selanjutnya untuk melakukan search
# tavily sebenarnya bisa dipakai search juga,
# tapi disini pakai serper buat search, tavily buat extract content
# biar batas penggunaan free tiernya terbagi
def execute_searches(state: AgentState) -> AgentState:
    # ambil query dan konfigurasi search
    # idealnya konfigurais seperti ini jadi konstan
    # tapi diletakkan state juga tidak masalah,
    # terutama kalau mau diganti-ganti secara dinamis.
    queries = state["search_queries"]
    max_total_extracts = state.get("max_total_extracts", 10)

    query_results = {}
    all_results = []
    used_queries = []

    # standar, setiap query digunakan untuk search, lalu nanti digabung
    for query in queries:
        print(f"Sedang searching untuk query: {query}")
        results = serper_search(query, serper_api_key)
        query_results[query] = results
        all_results.extend(results)
        used_queries.append(query)

    state["used_queries"] += used_queries

    existing_results = state.get("raw_search_results", [])
    state["raw_search_results"] = existing_results + all_results

    print(f"Total hasil pencarian: {len(all_results)}")

    # logika deduplikasi
    # karena ada potensi query berbeda punya hasil yang sama
    # jadi dideduplikasi pakai URLnya
    # kalau mau lebih advanced bisa deduplikasi berdasarkan topik atau sejenisnya
    # tapi itu masalah lain lagi
    seen_urls = set()
    deduped_by_query = {}

    for query, results in query_results.items():
        deduped = []
        for result in results:
            url = result["link"]
            if url not in seen_urls:
                seen_urls.add(url)
                deduped.append(result)
        deduped_by_query[query] = deduped
        print(
            f"Total hasil pencarian dengan query '{query}': {len(deduped)} URL setelah deduplikasi"
        )

    num_queries = len(queries)
    urls_per_query = max_total_extracts // num_queries
    remainder = max_total_extracts % num_queries

    urls_to_extract = []

    # logika mengambil hasil
    # masing-masing query mengambil 10 hasil pencarian,
    # tapi maksimal yang mau dipakai cuma 10 saja untuk generate laporan
    # jadi dibagi2
    for i, (query, results) in enumerate(deduped_by_query.items()):
        slots = urls_per_query + (1 if i < remainder else 0)
        selected = results[:slots]
        urls_to_extract.extend(selected)
        print(f"Diambil {len(selected)} URL dari query '{query}'")

    print(f"Total URL untuk diextract: {len(urls_to_extract)}")

    extracted_content = []

    extracted_counter = 0

    # search dari serper maupun tavily hanya memberikan snippet pendek saja,
    # jadi pakai kemampuan ekstraksi informasi tavily untuk mendapatkan
    # konten utama dari websitenya
    for result in urls_to_extract:
        url = result["link"]
        print(f"Sedang ekstraksi untuk url: {url}")
        # ada potensi error pemanggilan API, jadi dibungkus try-except
        try:
            # pakai format markdown
            # sudah sekalian logika ekstraksi teks,
            # tidak perlu parsing lagi
            extract_result = tavily_client.extract(url, format="markdown")
            # kalau ekstraksi berhasil
            if extract_result and len(extract_result["results"]) > 0:
                content = extract_result["results"][0].get("raw_content", "")

                if content:
                    extracted_content.append(
                        {
                            "url": url,
                            "title": result["title"],
                            "query": result["query"],
                            "content": content,
                            "source": "tavily_extract",
                        }
                    )
                    print(
                        f"Ekstraksi berhasil, panjang konten: {len(content)} karakter"
                    )
                    extracted_counter += 1
                else:
                    print("Konten kosong, diganti pakai snippet saja")
                    extracted_content.append(
                        {
                            "url": url,
                            "title": result["title"],
                            "query": result["query"],
                            "content": result["snippet"],
                            "source": "serper_snippet",
                        }
                    )
            # kalau gagal, pakai snippet dari serper saja
            else:
                print("Ekstraksi gagal, fallback ke menggunakan snippet")
                extracted_content.append(
                    {
                        "url": url,
                        "title": result["title"],
                        "query": result["query"],
                        "content": result["snippet"],
                        "source": "serper_snippet",
                    }
                )
        # sama, kalau dari awal error, langsung saja pakai snippet
        except Exception as e:
            print(f"Ekstraksi gagal, fallback ke menggunakan snippet. Error: {e}")
            extracted_content.append(
                {
                    "url": url,
                    "title": result["title"],
                    "query": result["query"],
                    "content": result["snippet"],
                    "source": "serper_snippet",
                }
            )

    existing_extracted = state.get("extracted_content", [])
    state["extracted_content"] = existing_extracted + extracted_content

    print(
        f"Total URL yang berhasil diekstraksi: {extracted_counter} dari total {len(state['extracted_content'])}"
    )

    return state


ANALYIZE_REVIEWS_PROMPT = Template("""Analyze this extracted content for: {{product_name}}

EXTRACTED CONTENT FROM {{num_content}} SOURCES:
{{formatted_content}}

Extract and analyze the following. Return ONLY valid JSON:

{
  "pros": ["list of positive aspects mentioned"],
  "cons": ["list of negative aspects mentioned"],
  "sentiment": {
    "overall": "positive/negative/mixed/neutral",
    "positive_count": number,
    "negative_count": number,
    "total_reviews_analyzed": number
  },
  "bias_assessment": {
    "is_biased": true/false,
    "bias_indicators": ["reasons if biased"],
    "is_one_sided": true/false,
    "dominance": "positive/negative/balanced"
  },
  "better_sources": ["suggest 3-5 specific websites or platforms that would have better reviews for this product type"],
  ""
}

Be thorough and objective. Look for patterns of sponsored content, overly promotional language, or suspiciously uniform opinions.""")


# node selanjutnya untuk analisis review
# ada kemungkinan hasil search penuh paid promote atau terlalu bias
# (positif semua atau negatif semua) atau mungkin kurang diverse
# tahap ini mencoba ekstraksi dulu atribut dari konten tidak terstruktur
# menjadi konten terstruktur untuk tahap validasi selanjutnya
def analyze_reviews(state: AgentState) -> AgentState:
    # tahap ini perlu nama produk serta konten hasil searching
    product_name = state["product_name"]
    extracted_content = state["extracted_content"]

    # sebelum dimasukkan ke LLM, dijadikan teks panjang dulu

    # bertindak sebagai separator
    formatted_content = "[CONTENT START]\n"
    for i, item in enumerate(extracted_content, 1):
        formatted_content += f"SOURCE {i}:\n"
        formatted_content += f"Title: {item['title']}\n"
        formatted_content += f"URL: {item['url']}\n"
        formatted_content += f"Query: {item['query']}\n"
        formatted_content += f"Content Type: {item['source']}\n"
        # Untuk konten yang terlalu panjang
        # idealnya mungkin bisa di-summarize dulu daripada langsung potong
        # atau bahkan langsung saja ekstraksi pros cons nya per kontent
        # tapi itu untuk nanti, silahkan eksplorasi sendiri
        # ini tujuannya agar bisa sekali panggil LLM saja biar tidak boros free tier LLM yang dipakai
        # kalau mau eksperimen, langsung ubah saja batasnya
        formatted_content += f"Content:\n{item['content'][:2000]}...\n"
        formatted_content += "[CONTENT END]\n"

    prompt = ANALYIZE_REVIEWS_PROMPT.render(
        product_name=product_name,
        num_content=len(extracted_content),
        formatted_content=formatted_content,
    )

    response = llm.invoke(prompt)

    # parsing JSON
    # kalau LLM yang digunakan mendukung JSON mode,
    # bisa langsung dimanfaatkan saja daripada repor parsing sendiri
    # idealnya ada logika retry untuk generate ulang
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        analysis = json.loads(repair_json(content))

        state["extracted_reviews"] = {
            "pros": analysis["pros"],
            "cons": analysis["cons"],
            "sentiment": analysis["sentiment"],
        }
        state["bias_assessment"] = analysis["bias_assessment"]
        state["better_sources"] = analysis["better_sources"]

        print(f"Analisis review selesai - Sentimen: {analysis['sentiment']['overall']}")
        return state
    except json.JSONDecodeError as e:
        print(f"Gagal parsing hasil analisis: {e}")
        # Provide minimal defaults
        state["extracted_reviews"] = {
            "pros": ["Unable to extract"],
            "cons": ["Unable to extract"],
            "sentiment": {
                "overall": "unknown",
                "positive_count": 0,
                "negative_count": 0,
                "total_reviews_analyzed": 0,
            },
        }
        state["bias_assessment"] = {
            "is_biased": False,
            "bias_indicators": [],
            "is_one_sided": False,
            "dominance": "unknown",
        }
        state["better_sources"] = []
        return state


VALIDATE_RESEARCH_PROMPT = Template("""Validate the research quality for: {{product_name}}

Previously used search queries:
{{previous_queries}}

EXTRACTED DATA:
Pros: {{review_pros}}
Cons: {{review_cons}}
Sentiment: {{review_sentiment}}
Bias Assessment: {{bias_assessment}}

Determine:
1. Do we have enough information for an unbiased final review?
2. Is the data too biased or one-sided?
3. Are there critical gaps that may make the overall sentiment unreliable? (For example: lack of actual long term use review)

Your feedback should focus on balancing the data when you see an angle that is yet to be explored.
When it seems like the reviews are too positive but the negative side hasn't been searched, give feedback to explore that side. And vice versa.
When it seems too one sided but the search queries have covered enough ground, then it is okay to accept as sufficient.

Return ONLY valid JSON:
{
  "is_sufficient": true/false,
  "feedback": "specific guidance on what to search for next if insufficient, or empty string if sufficient",
  "reasoning": "brief explanation of decision"
}""")


# tahap terakhir sebelum menentukan apakah perlu mencari data lagi
# validasi informasi yang sudah distruktur untuk menentukan
# apakah terlalu bias / terlalu uniform / kurang kuat pendapatnya
# untuk mencari tahu apa perlu mencari data lagi
def validate_research(state: AgentState) -> AgentState:
    product_name = state["product_name"]
    extracted_reviews = state["extracted_reviews"]
    bias_assessment = state["bias_assessment"]
    iteration = state["iteration_count"]
    used_queries = state["used_queries"]
    used_queries = "\n".join([f" - {uq}" for uq in used_queries])

    prompt = VALIDATE_RESEARCH_PROMPT.render(
        product_name=product_name,
        previous_queries=used_queries,
        pros=extracted_reviews["pros"],
        cons=extracted_reviews["cons"],
        sentiment=extracted_reviews["sentiment"],
        bias_assessment=bias_assessment,
    )

    response = llm.invoke(prompt)

    # sama, logika parsing sederhana
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        validation = json.loads(repair_json(content))

        # kalau sudah menyentuh batas iterasi, maupun masih kurang
        # langsung saja hasilkan jawaban
        if iteration >= MAX_ITERATION - 1:
            validation["is_sufficient"] = True
            validation["feedback"] = ""
            print(
                "Maksimum iterasi pencarian sudah tercapai, langsung menghasilkan laporan akhir"
            )

        state["validator_feedback"] = validation["feedback"]
        state["iteration_count"] = iteration + 1

        print(
            f"Hasil validasi: {'Cukup' if validation['is_sufficient'] else 'Perlu riset lagi'}"
        )
        print(f"Reasoning: {validation['reasoning']}")

        state["is_sufficient"] = validation["is_sufficient"]

        return state
    # kalau parsing gagal
    except json.JSONDecodeError as e:
        print(f"Gagal parsing validasi: {e}")
        state["validator_feedback"] = ""
        state["_validation_result"] = True
        state["iteration_count"] = iteration + 1
        return state


RECOMMENDATION_PROMPT = Template("""Generate a comprehensive review report for: {{product_name}}

DATA:
Pros: {{review_pros}}
Cons: {{review_cons}}
Overall Sentiment: {{overall_sentiment}}
Positive Reviews: {{num_positive_reviews}}
Negative Reviews: {{num_negative_reviews}}
Total Reviews Analyzed: {{total_reviews}}
Bias Assessment: {{bias_assessment}}

Be objective and clear. If data is limited or biased, mention it in the recommendation.

Create a markdown report in Indonesian language with these sections:

```
# Hasil analisis review {{product_name}}

## Sentimen keseluruhan
[Summary of general sentiment]

## Statistik review
- Total review: X
- Review positif: X
- Review negatif: X
- Kecenderungan sentimen: [seimbang/cenderung positif/cenderung negatif]

## Red Flag
[List any bias indicators, warning signs, or concerns. If none, state "No significant red flags detected" in Indonesian]

## Pros
[Detailed list of positive aspects]

## Cons
[Detailed list of negative aspects]

## Rekomendasi akhir
[Balanced recommendation based on all data, including confidence level in the assessment]
```""")


# tahap paling terakhir, langsung generate laporan.
def generate_final_report(state: AgentState) -> AgentState:
    product_name = state["product_name"]
    extracted_reviews = state["extracted_reviews"]
    bias_assessment = state["bias_assessment"]
    sentiment = extracted_reviews["sentiment"]

    prompt = RECOMMENDATION_PROMPT.render(
        product_name=product_name,
        review_pros=extracted_reviews["pros"],
        review_cons=extracted_reviews["cons"],
        overall_sentiment=sentiment["overall"],
        num_positive_reviews=sentiment["positive_count"],
        num_negative_reviews=sentiment["negative_count"],
        total_reviews=sentiment["total_reviews_analyzed"],
        bias_assessment=bias_assessment,
    )

    response = llm.invoke(prompt)
    # simpan dalam state
    state["final_report"] = response.content
    print("Laporan akhir sudah selesai dibuat.")
    return state


# fungsi untuk routing
def should_continue_research(state: AgentState) -> str:
    if state.get("is_sufficient", True):
        return "generate_report"
    else:
        return "continue_research"


# merangkai graf keseluruhan workflow
def create_research_graph():
    """Build the LangGraph workflow"""
    workflow = StateGraph(AgentState)

    workflow.add_node("generate_queries", generate_search_queries)
    workflow.add_node("execute_searches", execute_searches)
    workflow.add_node("analyze_reviews", analyze_reviews)
    workflow.add_node("validate", validate_research)
    workflow.add_node("generate_report", generate_final_report)

    workflow.set_entry_point("generate_queries")

    workflow.add_edge("generate_queries", "execute_searches")
    workflow.add_edge("execute_searches", "analyze_reviews")
    workflow.add_edge("analyze_reviews", "validate")

    workflow.add_conditional_edges(
        "validate",
        should_continue_research,
        {"continue_research": "generate_queries", "generate_report": "generate_report"},
    )

    workflow.add_edge("generate_report", END)

    return workflow.compile()


def run_research_agent(product_name: str, max_total_extracts: int = 10):
    # state awal untuk input
    initial_state = AgentState(
        product_name=product_name,
        search_queries=[],
        used_queries=[],
        raw_search_results=[],
        extracted_content=[],
        extracted_reviews=None,
        bias_assessment=None,
        better_sources=[],
        validator_feedback=None,
        iteration_count=0,
        final_report=None,
        max_total_extracts=max_total_extracts,
    )
    # inisiasi workflow
    # harusnya ini cukup dilakukan sekali saja saat inisiasi aplikasi
    graph = create_research_graph()

    print(f"\n{'=' * 60}")
    print(f"Memulai riset review untuk produk: {product_name}")
    print(f"Maksimal informasi yang diekstraksi tahap pencarian: {max_total_extracts}")
    print(f"{'=' * 60}\n")

    final_state = graph.invoke(initial_state)

    print(f"\n{'=' * 60}")
    print("Riset selesai!")
    print(f"{'=' * 60}\n")

    return final_state["final_report"]


if __name__ == "__main__":
    product = "MSI GeForce RTX 4070 Ti GAMING X"

    report = run_research_agent(product, max_total_extracts=10)

    print("\n" + "=" * 60)
    print("Laporan akhir")
    print("=" * 60 + "\n")
    print(report)

    # bisa juga disimpan ke file.
    with open(f"{product.replace(' ', '_')}_review.md", "w") as f:
        f.write(report)
