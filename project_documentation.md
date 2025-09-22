# Project Documentation: Laptop Recommendation System

## Overview
This project builds a recommendation system for business laptops (focused on Lenovo ThinkPad E14 Gen 5 and HP ProBook models). It integrates web scraping, PDF processing, LLM-based data extraction, a RESTful API, a web UI, and a CLI chatbot. The system uses Google's Gemini LLM for structured data extraction and natural language responses.

Key Technologies:
- **Python Libraries**: FastAPI (API), Streamlit (UI), OpenAI (Gemini client), Crawl4AI (web crawling), PyPDF (PDF extraction), Tenacity (retries).
- **Async Programming**: Asyncio for concurrent tasks.
- **Persistence**: JSON for datasets and chat history; logs for debugging.
- **Error Handling**: Retries, logging, and trace IDs in API.

## Components

### 1. Data Pipeline (`data_and_modeling.py`)
- **Purpose**: Scrape product pages, download spec PDFs, extract text, and use LLM to build a structured JSON dataset.
- **Workflow**:
  1. Define models (hardcoded: Lenovo/HP laptops) with URLs and PDF links.
  2. Crawl web pages asynchronously using Crawl4AI (with optional JS for "Load More").
  3. Download PDFs with retries (Tenacity) and extract text using PyPDF.
  4. Use Gemini LLM to extract fields (e.g., price, specs) from web/markdown and PDF text.
  5. Save outputs: Markdown (web), TXT (PDF), JSON (dataset).
- **Key Functions**:
  - `crawl_dynamic_content()`: Async web crawl.
  - `download_and_extract_pdf()`: Blocking PDF download/extract (run in executor).
  - `extract_data_with_llm()`: Async LLM call for JSON extraction.
  - `process_model()`: Per-model processing (concurrent with `asyncio.gather`).
- **Outputs**: `dataset/laptop_dataset.json` (list of dicts with model_name, extracted_data, etc.).
- **Dependencies**: Crawl4AI, PyPDF, OpenAI, Tenacity.
- **Running**: `python data_and_modeling.py`.

### 2. Backend API (`api.py`)
- **Purpose**: Serve the dataset via REST endpoints and handle LLM-powered queries.
- **Workflow**:
  1. Load dataset on startup (cached in memory).
  2. Maintain chat history in memory.
  3. Use Gemini for recommendations and chat responses.
  4. Format responses as tables or JSON.
- **Endpoints**:
  - GET `/api/v1/catalog`: Full dataset.
  - GET `/api/v1/offers`: Prices only.
  - GET `/api/v1/reviews`: Reviews summary.
  - POST `/api/v1/search_and_recommendations`: Body: {budget, specs, preferences}. Returns table-formatted recommendations.
  - POST `/api/v1/chat`: Body: {question}. Returns table-formatted response with history.
- **Key Functions**:
  - `format_dataset_for_llm()`: Prepare context for LLM.
  - `chatbot()`: LLM query with history.
  - `recommender_query()`: Standalone recommendation.
  - `llm_output_to_table()`: Convert JSON to Markdown table.
- **Error Handling**: Middleware for trace IDs and exceptions.
- **Dependencies**: FastAPI, Pydantic, OpenAI.
- **Running**: `uvicorn api:app --reload`.

### 3. Frontend UI (`frontend.py`)
- **Purpose**: User-friendly interface to interact with the API.
- **Workflow**:
  1. Tabs: Explore & Compare (search/recommend), Reviews Intelligence (trends), Chatbot (conversational).
  2. Fetch data via API with retries (Tenacity).
  3. Render responses as tables or cards.
- **Key Functions**:
  - `fetch_data()`: API calls with retries.
  - `render_table()`, `render_laptop_card()`: UI rendering.
  - Session state for chat history.
- **Dependencies**: Streamlit, Requests, Tenacity.
- **Running**: `streamlit run frontend.py`.

### 4. CLI Chatbot (`llm.py`)
- **Purpose**: Standalone tool for querying the dataset via LLM (interactive or scripted).
- **Workflow**:
  1. Load dataset and format for LLM.
  2. Load/save chat history from JSON.
  3. Use Gemini for responses with retries.
- **Modes**:
  - Interactive: Prompt for questions; supports greetings/non-laptop queries.
  - Non-interactive: Run predefined queries.
- **Key Functions**:
  - `chatbot_recommender_query()`: Async LLM call with history.
  - `save_chat_history()`, `load_chat_history()`: Persistence.
- **Dependencies**: OpenAI, Tenacity, Argparse.
- **Running**: See Usage in README.

## Data Flow
1. Run data pipeline → Generate dataset.
2. Start API → Load dataset.
3. Use Frontend/CLI → Query API/LLM → Get recommendations.

## Security Notes
- API keys in `.env` (not committed).
- No auth in API (add JWT for production).
- SSL warnings ignored for PDFs (use cautiously).

## Testing
- Unit: Test individual functions (e.g., LLM extraction).
- Integration: Run pipeline → API → Frontend.
- Edge Cases: Empty queries, network failures.

## Deployment
- Dockerize: Create Dockerfile for API/Frontend.
- Host: Heroku/Vercel for Streamlit; Render/Fly.io for FastAPI.
- Scale: Add database (e.g., SQLite) for larger datasets.

## Future Improvements
- Dynamic model addition (not hardcoded).
- Setting up DB.
- More LLMs (e.g., OpenAI GPT).
- Real-time data updates via scheduler.
- User auth in API/UI.

For questions, refer to logs or code comments.