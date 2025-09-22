import asyncio
import nest_asyncio
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
import requests
from io import BytesIO
from pypdf import PdfReader
import json
import warnings
from urllib3.exceptions import InsecureRequestWarning
from openai import AsyncOpenAI
import os
from dotenv import load_dotenv
import traceback
import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ------------------ Paths Setup ------------------ #
BASE_DIR = os.getcwd()
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ------------------ Setup Logging ------------------ #
log_file = os.path.join(LOG_DIR, "app.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file , encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# ------------------ Init ------------------ #
load_dotenv()
nest_asyncio.apply()

warnings.simplefilter('ignore', InsecureRequestWarning)

GEMINI_API_KEY = os.getenv("Gemini_Key", "")
if not GEMINI_API_KEY:
    logging.critical("Gemini API key not found in environment variables!")

async_gemini_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

# ------------------ Core Functions ------------------ #
async def crawl_dynamic_content(url, output_path, js_code=None):
    """Crawl web page with optional JS execution and save as markdown"""
    try:
        async with AsyncWebCrawler() as crawler:
            config = CrawlerRunConfig(
                cache_mode='ENABLED',
                js_code=js_code or [],
            )
            result = await crawler.arun(url=url, config=config)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result.markdown)

            logging.info(f"Markdown saved to {output_path}")
            return result.markdown
    except Exception as e:
        logging.error(f"Failed to crawl {url}: {e}")
        logging.debug(traceback.format_exc())
        return None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(requests.exceptions.RequestException),
    reraise=True
)
def _download_pdf(pdf_url):
    """Helper to download PDF with retry logic"""
    return requests.get(pdf_url, verify=False, timeout=30)


def download_and_extract_pdf(pdf_url, output_txt_path):
    """Blocking call - run in executor for async."""
    try:
        response = _download_pdf(pdf_url)
        if response.status_code == 200:
            pdf_file = BytesIO(response.content)
            reader = PdfReader(pdf_file)
            text = ""

            for page_num, page in enumerate(reader.pages, start=1):
                try:
                    text += page.extract_text() + "\n"
                except Exception as e:
                    logging.warning(f"Failed to extract text from page {page_num} in {pdf_url}: {e}")

            with open(output_txt_path, "w", encoding="utf-8") as f:
                f.write(text)

            logging.info(f"PDF text saved to {output_txt_path}")
            return text
        else:
            logging.error(f"Failed to download PDF {pdf_url}, status code {response.status_code}")
            return None
    except Exception as e:
        logging.error(f"Exception downloading/parsing PDF {pdf_url}: {e}")
        logging.debug(traceback.format_exc())
        return None


async def extract_data_with_llm(text, prompt):
    """Run LLM extraction asynchronously with AsyncOpenAI"""
    if not text:
        return {}
    try:
        response = await async_gemini_client.chat.completions.create(
            model="gemini-2.5-flash-lite",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that extracts structured data from text."},
                {"role": "user", "content": f"{prompt}\n\nText: {text}"}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        logging.error(f"LLM extraction failed: {e}")
        logging.debug(traceback.format_exc())
        return {}


# ------------------ Async Task per Model ------------------ #
async def process_model(model, js_code):
    logging.info(f"Processing {model['name']}...")

    try:
        web_content = await crawl_dynamic_content(model["product_url"], model["md_path"], js_code=js_code)

        # Run blocking PDF work in thread executor
        loop = asyncio.get_event_loop()
        specs_text = await loop.run_in_executor(None, download_and_extract_pdf, model["spec_pdf"], model["txt_path"])

        web_prompt = """
            Extract the following fields in JSON format from the web content:
            - price
            - currency
            - availability
            - shipping_eta
            - promo_badges
            - seller
            - review_count
            - average_rating
            - review_excerpts
            - qa_excerpts
            If a field is not found, use null.
        """

        specs_prompt = """
            Extract key technical specifications in JSON format from the PDF text:
            - processor
            - memory
            - storage
            - display
            - battery
            - ports
            - other relevant specs
            If not found, use null.
        """

        # Run LLM extractions concurrently
        tasks = []
        if web_content:
            tasks.append(extract_data_with_llm(web_content, web_prompt))
        else:
            tasks.append(asyncio.sleep(0, result={}))  # dummy empty

        if specs_text:
            tasks.append(extract_data_with_llm(specs_text, specs_prompt))
        else:
            tasks.append(asyncio.sleep(0, result={}))

        web_extracted, specs_extracted = await asyncio.gather(*tasks)

        extracted_data = {**web_extracted, "technical_specs": specs_extracted}

        return {
            "model_name": model["name"],
            "specs_text": specs_text,
            "web_content_markdown": web_content,
            "extracted_data": extracted_data
        }

    except Exception as e:
        logging.error(f"Unexpected failure processing {model['name']}: {e}")
        logging.debug(traceback.format_exc())
        return None




# ------------------ Main Workflow ------------------ #
async def main():
    models = [
        {
            "name": "Lenovo ThinkPad E14 Gen 5 (Intel)",
            "product_url": "https://www.lenovo.com/us/en/p/laptops/thinkpad/thinkpade/thinkpad-e14-gen-5-14-inch-intel/len101t0064",
            "spec_pdf": "https://psref.lenovo.com/syspool/Sys/PDF/ThinkPad/ThinkPad_E14_Gen_5_Intel/ThinkPad_E14_Gen_5_Intel_Spec.pdf",
            "md_path": os.path.join(DATASET_DIR,"lenovo_intel.md"),
            "txt_path": os.path.join(DATASET_DIR,"lenovo_intel_specs.txt")
        },
        {
            "name": "Lenovo ThinkPad E14 Gen 5 (AMD)",
            "product_url": "https://www.lenovo.com/us/en/p/laptops/thinkpad/thinkpade/thinkpad-e14-gen-5-14-inch-amd/len101t0068",
            "spec_pdf": "https://psref.lenovo.com/syspool/Sys/PDF/ThinkPad/ThinkPad_E14_Gen_5_AMD/ThinkPad_E14_Gen_5_AMD_Spec.pdf",
            "md_path": os.path.join(DATASET_DIR,"lenovo_amd.md"),
            "txt_path": os.path.join(DATASET_DIR,"lenovo_amd_specs.txt")
        },
        {
            "name": "HP ProBook 450 G10",
            "product_url": "https://www.hp.com/us-en/shop/pdp/hp-probook-450-156-inch-g10-notebook-pc-wolf-pro-security-edition-p-8l0e0ua-aba-1",
            "spec_pdf": "https://h20195.www2.hp.com/v2/GetPDF.aspx/c08504822.pdf",
            "md_path": os.path.join(DATASET_DIR,"hp_450.md"),
            "txt_path": os.path.join(DATASET_DIR,"hp_450_specs.txt")
        },
        {
            "name": "HP ProBook 440 G11",
            "product_url": "https://www.hp.com/us-en/shop/pdp/hp-probook-440-14-inch-g11-notebook-pc-p-a3rn5ua-aba-1",
            "spec_pdf": "https://h20195.www2.hp.com/v2/getpdf.aspx/c08947328.pdf",
            "md_path": os.path.join(DATASET_DIR,"hp_440.md"),
            "txt_path": os.path.join(DATASET_DIR,"hp_440_specs.txt")
        }
    ]

    js_code = [
        "const loadMoreButton = Array.from(document.querySelectorAll('button')).find(button => button.textContent.includes('Load More')); loadMoreButton && loadMoreButton.click();",
    ]

    # Run all models concurrently
    tasks = [process_model(model, js_code) for model in models]
    results = await asyncio.gather(*tasks)

    # Filter out failed ones (None)
    dataset = [r for r in results if r]

    try:
        dataset_file = os.path.join(DATASET_DIR, "laptop_dataset.json")
        with open(dataset_file, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=4)
        logging.info("Dataset saved to {dataset_file}")
    except Exception as e:
        logging.critical(f"Failed to save dataset: {e}")
        logging.debug(traceback.format_exc())


# ------------------ Runner ------------------ #
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        logging.critical(f"Main execution failed: {e}")
        logging.debug(traceback.format_exc())
