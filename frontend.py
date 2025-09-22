import streamlit as st
import requests
import logging
import traceback
import os
import json
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ------------------ Paths Setup ------------------ #
BASE_DIR = os.getcwd()
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(LOG_DIR, exist_ok=True)

# ------------------ Setup Logging ------------------ #
log_file = os.path.join(LOG_DIR, "streamlit_app.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# ------------------ Config ------------------ #
load_dotenv()

# Base URL for the FastAPI backend
API_URL = os.getenv("API_URL", "")
logging.info(f"Using API_URL: {API_URL}")


# ------------------ Helper ------------------ #
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    reraise=True,
)
def _call_backend(method: str, url: str, params=None):
    if method == "POST":
        return requests.post(url, json=params, timeout=20)
    else:
        return requests.get(url, timeout=20)


def fetch_data(endpoint, params=None):
    """Fetch data from FastAPI backend with retry + error handling."""
    try:
        url = f"{API_URL}/{endpoint}"
        if params:
            logging.info(f"POST {url} with params: {params}")
            response = _call_backend("POST", url, params)
        else:
            logging.info(f"GET {url}")
            response = _call_backend("GET", url)

        response.raise_for_status()
        data = response.json()
        logging.info(f"Successful response from {endpoint}")
        return data

    except requests.exceptions.RequestException as e:
        logging.error(f"Request error: {e}")
        logging.debug(traceback.format_exc())
        st.error("⚠️ Backend is temporarily unavailable. Please try again later.")
    except Exception as e:
        logging.error(f"Unexpected error in fetch_data: {e}")
        logging.debug(traceback.format_exc())
        st.error("⚠️ An unexpected error occurred.")
    return None


# ------------------ Pretty Renderers ------------------ #
def render_table(data_list):
    """Render a list of dicts as a nice Streamlit table"""
    if not data_list:
        st.info("No data available.")
        return
    st.table(data_list)


def render_laptop_card(laptop):
    """Pretty card-style render for one laptop dict"""
    st.markdown(f"### 💻 {laptop.get('model_name', 'Unknown Model')}")

    if "rationale" in laptop and laptop["rationale"]:
        st.markdown(f"**Why it fits:** {laptop['rationale']}")

    # Display Options
    if "display_options" in laptop and isinstance(laptop["display_options"], list):
        st.markdown("**Display Options:**")
        disp_rows = []
        for opt in laptop["display_options"]:
            disp_rows.append({
                "Size": opt.get("size", ""),
                "Resolution": opt.get("resolution", ""),
                "Features": opt.get("features", ""),
                "Touchscreen": "✅" if opt.get("touchscreen") else "❌"
            })
        st.table(disp_rows)

    # Technical Specs
    if "technical_specs" in laptop and isinstance(laptop["technical_specs"], dict):
        st.markdown("**Technical Specs:**")
        spec_rows = [{"Spec": k, "Details": v} for k, v in laptop["technical_specs"].items()]
        st.table(spec_rows)


def render_response(resp):
    """Render chatbot/backend responses in a user-friendly way"""
    if not resp:
        st.info("No response.")
        return

    # Try parse JSON
    try:
        parsed = json.loads(resp) if isinstance(resp, str) else resp
    except Exception:
        st.markdown(resp)
        return

    if isinstance(parsed, dict):
        # Single laptop dict
        render_laptop_card(parsed)
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                render_laptop_card(item)
            else:
                st.markdown(str(item))
    else:
        st.markdown(str(parsed))


# ------------------ Tabs ------------------ #
def explore_compare():
    st.header("Explore & Compare Laptops")
    st.write("Filter laptops by budget, specs, and preferences. View recommendations in attractive format.")

    budget = st.text_input("Budget (e.g., $1000)")
    specs = st.text_input("Specifications (e.g., 16GB RAM, Intel)")
    preferences = st.text_input("Preferences (e.g., Good battery life)")

    if st.button("Search / Recommend Laptops"):
        params = {"budget": budget, "specs": specs, "preferences": preferences}
        results = fetch_data("search_and_recommendations", params=params)

        if results:
            st.subheader("Search & Recommendation Results")
            render_response(results.get("recommendations_table"))


def reviews_intelligence():
    st.header("Reviews Intelligence")
    st.write("Analyze reviews trends, volume, and top themes.")

    reviews_data = fetch_data("reviews")
    if reviews_data:
        st.subheader("Review Volume & Rating Trends")
        st.table(reviews_data.get("reviews", []))


def chat_recommend():
    st.header("Chatbot")
    st.write("Ask questions and get laptop answers/recommendations.")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    question = st.text_area("Ask a question about laptops:")

    if st.button("Send Question"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            params = {"question": question}
            response_data = fetch_data("chat", params=params)

            if response_data:
                bot_reply = response_data.get("response_table", "No response received")
                st.session_state["chat_history"].append({"user": question, "bot": bot_reply})

    if st.session_state["chat_history"]:
        st.subheader("Conversation History")
        for entry in st.session_state["chat_history"]:
            st.markdown(f"**You:** {entry['user']}")
            render_response(entry['bot'])

    st.write("Or, try quick laptop recommendations.")
    if st.button("Get Default Recommendations"):
        params = {"budget": "$1000", "specs": "16GB RAM, Intel", "preferences": "Good battery life"}
        recommendations_data = fetch_data("search_and_recommendations", params=params)
        if recommendations_data:
            st.subheader("Recommended Laptops")
            render_response(recommendations_data.get("recommendations_table"))


# ------------------ Layout ------------------ #
st.title("💻 Laptop Recommendation System")

tabs = ["Explore & Compare", "Reviews Intelligence", "Chatbot"]
selected_tab = st.selectbox("Choose a tab", tabs)

try:
    if selected_tab == "Explore & Compare":
        explore_compare()
    elif selected_tab == "Reviews Intelligence":
        reviews_intelligence()
    elif selected_tab == "Chatbot":
        chat_recommend()
except Exception as e:
    logging.critical(f"Critical error in Streamlit app: {e}")
    st.error("⚠️ An unexpected application error occurred.")
