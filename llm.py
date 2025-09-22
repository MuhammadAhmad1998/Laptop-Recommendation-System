import json
import os
import argparse
import asyncio
from dotenv import load_dotenv
import logging
import traceback
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ------------------ Paths Setup ------------------ #
BASE_DIR = os.getcwd()
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ------------------ Setup Logging ------------------ #
log_file = os.path.join(LOG_DIR, "chatbot.log")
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

async_gemini_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# ------------------ Dataset ------------------ #
def load_dataset(file_name="laptop_dataset.json"):
    file_path = os.path.join(DATASET_DIR, file_name)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
        logging.info(f"Dataset loaded from {file_path}")
        return dataset
    except FileNotFoundError:
        logging.critical(f"Dataset file not found: {file_path}")
        return []
    except Exception as e:
        logging.error(f"Error loading dataset: {e}")
        logging.debug(traceback.format_exc())
        return []


def format_dataset_for_llm(dataset):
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
        logging.info("Dataset formatted for LLM context")
        return json.dumps(formatted, indent=2)
    except Exception as e:
        logging.error(f"Error formatting dataset: {e}")
        logging.debug(traceback.format_exc())
        return "[]"

# ------------------ LLM Chatbot ------------------ #
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=4, max=20),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
async def chatbot_recommender_query(question, dataset_context, chat_history):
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

        response = await async_gemini_client.chat.completions.create(
            model="gemini-2.5-flash-lite",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Question: {question}"}
            ],
            response_format={"type": "json_object"}
        )

        bot_reply = response.choices[0].message.content
        chat_history.append({"user": question, "bot": bot_reply})

        logging.info(f"Processed user question: {question}")
        return bot_reply, chat_history

    except Exception as e:
        logging.error(f"Error during chatbot query: {e}")
        logging.debug(traceback.format_exc())
        return '{"error": "Unable to process the request right now."}', chat_history


# ------------------ History Persistence ------------------ #
def save_chat_history(chat_history, session_id="default_session"):
    try:
        os.makedirs("chat_history", exist_ok=True)
        with open(f"chat_history/{session_id}.json", "w", encoding="utf-8") as f:
            json.dump(chat_history, f, indent=2)
        logging.info(f"Chat history saved for session {session_id}")
    except Exception as e:
        logging.error(f"Failed to save chat history: {e}")


def load_chat_history(session_id="default_session"):
    try:
        with open(f"chat_history/{session_id}.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    except Exception as e:
        logging.error(f"Error loading chat history: {e}")
        return []


# ------------------ CLI Entry ------------------ #
async def interactive_mode(dataset, session_id):
    context = format_dataset_for_llm(dataset)
    chat_history = load_chat_history(session_id)

    while True:
        try:
            question = input("Ask a question (or type 'exit'): ")
            if question.lower() == "exit":
                print("Exiting chatbot...")
                save_chat_history(chat_history, session_id)
                break

            response, chat_history = await chatbot_recommender_query(question, context, chat_history)
            print("\nBot Response:")
            print(response)

        except KeyboardInterrupt:
            print("\nInterrupted. Saving history...")
            save_chat_history(chat_history, session_id)
            break
        except Exception as e:
            logging.error(f"Unexpected error in interactive mode: {e}")
            logging.debug(traceback.format_exc())
            print("An error occurred. Try again.")


async def non_interactive_mode(dataset, session_id):
    context = format_dataset_for_llm(dataset)
    chat_history = load_chat_history(session_id)

    # Example scripted queries
    queries = [
        "Suggest a laptop under $1000 with 16GB RAM",
        "Compare HP and Lenovo models"
    ]

    for q in queries:
        response, chat_history = await chatbot_recommender_query(q, context, chat_history)
        print(f"\nQ: {q}\nA: {response}")

    save_chat_history(chat_history, session_id)


# ------------------ Runner ------------------ #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Laptop Chatbot with Gemini")
    parser.add_argument("--dataset", default="laptop_dataset.json", help="Path to dataset JSON")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive chat mode")
    parser.add_argument("--non-interactive", action="store_true", help="Run scripted queries")
    parser.add_argument("--session", default="default_session", help="Session ID for chat history")

    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    if not dataset:
        logging.critical("No dataset available. Exiting.")
        exit(1)

    if args.interactive:
        asyncio.run(interactive_mode(dataset, args.session))
    elif args.non_interactive:
        asyncio.run(non_interactive_mode(dataset, args.session))
    else:
        print("Please specify --interactive or --non-interactive mode.")
