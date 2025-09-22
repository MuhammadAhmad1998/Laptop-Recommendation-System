# Laptop Recommendation System

This project is a full-stack application for recommending business laptops (e.g., Lenovo ThinkPad and HP ProBook models). It scrapes product data from manufacturer websites, extracts specifications using LLMs (Gemini), builds a dataset, and provides a backend API, frontend UI, and CLI chatbot for querying and recommendations.

## Features
- **Data Scraping & Modeling**: Crawls product pages, downloads spec PDFs, extracts text, and uses LLM to structure data into a JSON dataset.
- **Backend API**: FastAPI endpoints for catalog, offers, reviews, search/recommendations, and conversational chat.
- **Frontend UI**: Streamlit app for exploring laptops, viewing reviews, and chatting with a recommendation bot.
- **CLI Chatbot**: Interactive or non-interactive LLM-based chatbot for querying laptop data.
- **LLM Integration**: Uses Google's Gemini model for data extraction and natural language responses.
- **Retry Logic & Logging**: Robust error handling with Tenacity retries and detailed logging.
- **Persistence**: Chat history saved to JSON files; dataset cached in memory for API.

## Architecture
- **Data Pipeline** (`data_and_modeling.py`): Asynchronous web crawling (Crawl4AI), PDF extraction (PyPDF), LLM extraction (Gemini).
- **API Backend** (`api.py`): FastAPI with endpoints for data access and LLM-powered queries.
- **Frontend** (`frontend.py`): Streamlit UI that interacts with the API.
- **Standalone LLM Chatbot** (`llm.py`): CLI tool for direct interaction with the dataset via Gemini.
- **Directories**: 
  - `dataset/`: Stores scraped markdown, text, and JSON dataset.
  - `logs/`: Application logs.
  - `chat_history/`: CLI chatbot history (created on demand).
- **Environment**: Uses `.env` for API keys (e.g., Gemini_Key).

## Prerequisites
- Python 3.10+
- Google Gemini API key (sign up at [Google AI Studio](https://aistudio.google.com/)).
- Install dependencies: `pip install -r requirements.txt`

## Installation
1. Clone the repository:
- git clone <your-repo-url>
- cd <repo-name></repo-name></your-repo-url>
2. Create a `.env` file in the root directory with your Gemini API key:
- Gemini_Key=your_gemini_api_key_here
- API_URL=http://localhost:8000/api/v1  # For frontend; update if deploying
3. Install dependencies:
- pip install -r requirements.txt
4. Run the data pipeline to generate the dataset:
- python data_and_modeling.py
This creates `dataset/laptop_dataset.json` and supporting files.

## Usage

### 1. Run the Data Pipeline (python data_and_modeling.py)
- Outputs: Markdown from web pages, text from PDFs, and `laptop_dataset.json`.
- Logs: In `logs/app.log`.

### 2. Run the Backend API (uvicorn api:app --reload)
- Access at `http://localhost:8000`.
- Docs: `http://localhost:8000/docs`.
- Endpoints:
  - `/api/v1/catalog`: Get full dataset.
  - `/api/v1/offers`: Get model prices.
  - `/api/v1/reviews`: Get review summaries.
  - `/api/v1/search_and_recommendations` (POST): Recommend based on budget/specs/preferences.
  - `/api/v1/chat` (POST): Conversational query with history.

### 3. Run the Frontend UI (streamlit run frontend.py)
- Tabs: Explore & Compare, Reviews Intelligence, Chatbot.
- Interacts with the API (ensure API is running).

### 4. Run the CLI Chatbot (python llm.py --interactive/--non-interactive --session my_session)
Interactive mode / Non-interactive (scripted queries):
- Type questions; exit with 'exit'.
- History saved to `chat_history/my_session.json`.

## Environment Variables
- `Gemini_Key`: Required for LLM calls.
- `API_URL`: Base URL for frontend to call backend (default: http://localhost:8000/api/v1).

## Logging
- All scripts log to `logs/` (e.g., `app.log`, `api.log`, `streamlit_app.log`, `chatbot.log`).
- Levels: INFO for normal ops, ERROR for issues.

## Potential Issues
- PDF downloads may fail due to network/SSL; retries are built-in.
- LLM responses are JSON-formatted; parsing errors are logged.
- No internet? Data pipeline needs web access.

## Contributing
- Fork the repo.
- Create a feature branch.
- Submit a PR with clear descriptions.

## License
MIT License. See LICENSE file for details.