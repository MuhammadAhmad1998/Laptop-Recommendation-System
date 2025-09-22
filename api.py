from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import json
from openai import OpenAI
import os
from dotenv import load_dotenv
import logging
import traceback
import uuid
from typing import List, Dict, Any

# ------------------ Paths Setup ------------------ #
BASE_DIR = os.getcwd()
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ------------------ Setup Logging ------------------ #
log_file = os.path.join(LOG_DIR, "api.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# ------------------ Init ------------------ #
load_dotenv()

GEMINI_API_KEY = os.getenv("Gemini_Key", "")
if not GEMINI_API_KEY:
    logging.critical("Gemini API key not found in environment variables!")

gemini_client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# Initialize FastAPI app
app = FastAPI(title="Laptop Recommendation API", version="1.0")

# ------------------ Globals (cached dataset + history) ------------------ #
DATASET_CACHE: List[Dict[str, Any]] = []
CHAT_HISTORY: List[Dict[str, str]] = []


# ------------------ Event Handlers ------------------ #
@app.on_event("startup")
async def load_dataset_on_startup():
    """Cache dataset in memory when API starts"""
    global DATASET_CACHE
    file_path = os.path.join(DATASET_DIR, file_name="laptop_dataset.json")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            DATASET_CACHE = json.load(f)
        logging.info(f"Dataset cached: {len(DATASET_CACHE)} items")
    except FileNotFoundError:
        logging.critical("Dataset file not found: {file_path}")
        DATASET_CACHE = []
    except Exception as e:
        logging.error(f"Failed to cache dataset: {e}")
        logging.debug(traceback.format_exc())
        DATASET_CACHE = []


# ------------------ Dependencies ------------------ #
def get_dataset() -> List[Dict[str, Any]]:
    if not DATASET_CACHE:
        raise HTTPException(status_code=500, detail={"error": "Dataset not available"})
    return DATASET_CACHE


def get_chat_history() -> List[Dict[str, str]]:
    return CHAT_HISTORY


# ------------------ Helpers ------------------ #
def format_dataset_for_llm(dataset: List[Dict[str, Any]]) -> str:
    try:
        formatted = []
        for item in dataset:
            extracted = item.get("extracted_data", {})
            tech_specs = extracted.get("technical_specs", {})
            formatted.append({
                "model_name": item.get("model_name"),
                "price": extracted.get("price"),
                "currency": extracted.get("currency"),
                "availability": extracted.get("availability"),
                "shipping_eta": extracted.get("shipping_eta"),
                "promo_badges": extracted.get("promo_badges"),
                "seller": extracted.get("seller"),
                "review_count": extracted.get("review_count"),
                "average_rating": extracted.get("average_rating"),
                "review_excerpts": extracted.get("review_excerpts"),
                "qa_excerpts": extracted.get("qa_excerpts"),
                "technical_specs": {
                    "processor": tech_specs.get("processor"),
                    "memory": tech_specs.get("memory"),
                    "storage": tech_specs.get("storage"),
                    "display": tech_specs.get("display"),
                    "battery": tech_specs.get("battery"),
                    "ports": tech_specs.get("ports"),
                }
            })
        return json.dumps(formatted, indent=2)
    except Exception as e:
        logging.error(f"Error formatting dataset: {e}")
        logging.debug(traceback.format_exc())
        return "[]"


def chatbot(question: str, dataset_context: str, chat_history: List[Dict[str, str]]):
    try:
        history_context = "\n".join(
            [f"User: {entry['user']}\nBot: {entry['bot']}" for entry in chat_history]
        )

        prompt = f"""
        You are a helpful assistant that answers questions about business laptops using the provided dataset.

        ### Instructions:
        1. **Check user query type first:**
        - If the user greets you (e.g., "Hi", "Hello", "Good morning"), respond politely and naturally.
        - If the user asks something **not related to laptops** (e.g., general knowledge, jokes, personal questions), answer politely and directly **without referencing the dataset or chat history**.
        - If the user asks a **laptop-related question**, then:
            - Use the dataset and conversation history to answer.
            - If user ask opnion, provide pros and cons just.

        2. **When the question is laptop-related:**
        - Provide:
            - Model name and key matching specs
            - Price
            - Short rationale why it fits
        - If no match is found, suggest the closest alternatives.

        3. **Output requirements:**
        - Always output in a **structured JSON-like format** that can be parsed.
        - Provide concise answers (e.g., to dataset model names or specs).
        - If the question is about comparisons or details, reference the relevant models.

        ### Context for Laptop Queries:
        - Conversation history: {history_context}
        - Dataset: {dataset_context}
        """

        response = gemini_client.chat.completions.create(
            model="gemini-2.5-flash-lite",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Question: {question}"}
            ],
            response_format={"type": "json_object"}
        )

        bot_reply = response.choices[0].message.content
        chat_history.append({"user": question, "bot": bot_reply})
        return bot_reply, chat_history
    except Exception as e:
        logging.error(f"Chatbot error: {e}")
        logging.debug(traceback.format_exc())
        return '{"error": "Unable to process chatbot query"}', chat_history


def recommender_query(question: str, dataset_context: str):
    try:
        prompt = f"""
        You are a helpful assistant that answers questions about business laptops based on the dataset.
        If the question is not laptop-related, answer directly without dataset.
        Dataset: {dataset_context}
        """

        response = gemini_client.chat.completions.create(
            model="gemini-2.5-flash-lite",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Question: {question}"}
            ],
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.error(f"Recommender error: {e}")
        logging.debug(traceback.format_exc())
        return '{"error": "Unable to process recommender query"}'


def llm_output_to_table(llm_output: str) -> str:
    try:
        data = json.loads(llm_output)
        if isinstance(data, dict) and "recommendations" in data:
            data = data["recommendations"]
        if not isinstance(data, list):
            data = [data]
        if not data:
            return "No data available."

        headers = list(data[0].keys())
        table = "| " + " | ".join(headers) + " |\n"
        table += "| " + " | ".join(["---"] * len(headers)) + " |\n"

        for row in data:
            table += "| " + " | ".join(str(row.get(h, "")) for h in headers) + " |\n"

        return table
    except Exception as e:
        logging.error(f"Error parsing LLM output: {e}")
        logging.debug(traceback.format_exc())
        return f"Raw output (unparsed): {llm_output}"

# ------------------ Pydantic Models ------------------ #
class SearchQuery(BaseModel):
    budget: str = None
    specs: str = None
    preferences: str = None


class UserQuery(BaseModel):
    question: str


# ------------------ Error Handler ------------------ #
@app.middleware("http")
async def add_trace_id_and_handle_exceptions(request: Request, call_next):
    trace_id = str(uuid.uuid4())
    try:
        response = await call_next(request)
        response.headers["X-Trace-ID"] = trace_id
        return response
    except HTTPException as e:
        logging.error(f"[{trace_id}] HTTPException: {e.detail}")
        return JSONResponse(
            status_code=e.status_code,
            content={"error": e.detail, "trace_id": trace_id},
        )
    except Exception as e:
        logging.error(f"[{trace_id}] Unexpected error: {e}")
        logging.debug(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "trace_id": trace_id},
        )


# ------------------ API Endpoints ------------------ #
@app.get("/api/v1/catalog")
async def get_catalog(dataset=Depends(get_dataset)):
    return {"catalog": dataset}


@app.get("/api/v1/offers")
async def get_offers(dataset=Depends(get_dataset)):
    offers = [
        {"model_name": item["model_name"], "price": item["extracted_data"]["price"]}
        for item in dataset
    ]
    return {"offers": offers}


@app.get("/api/v1/reviews")
async def get_reviews(dataset=Depends(get_dataset)):
    reviews = [
        {
            "model_name": item["model_name"],
            "review_count": item["extracted_data"]["review_count"],
            "average_rating": item["extracted_data"]["average_rating"],
        }
        for item in dataset
    ]
    return {"reviews": reviews}


@app.post("/api/v1/search_and_recommendations")
async def search_and_recommendations(query: SearchQuery, dataset=Depends(get_dataset)):
    context = format_dataset_for_llm(dataset)
    query_string = (
        f"Search or recommend closest match for laptops with budget {query.budget}, "
        f"specs: {query.specs}, preferences: {query.preferences}"
    )
    recommendations = recommender_query(query_string, context)
    return {"recommendations_table": llm_output_to_table(recommendations)}


@app.post("/api/v1/chat")
async def chatbot_query(query: UserQuery, dataset=Depends(get_dataset), chat_history=Depends(get_chat_history)):
    context = format_dataset_for_llm(dataset)
    response, chat_history = chatbot(query.question, context, chat_history)
    return {"response_table": llm_output_to_table(response)}
