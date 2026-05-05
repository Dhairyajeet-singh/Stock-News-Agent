from google import genai
from google.genai import types
from datetime import date
import logging
import json
from config import GEMINI_API_KEY

api_key = GEMINI_API_KEY
logger = logging.getLogger(__name__)

# company_name = input('Enter company name: ')
company_name = "dlf"
def fetch_symbol(company_name:str) -> str:
    with open(r'D:\Advanced AI Programming\Trade helper\INVEX AI\news_agent\share_name_to_symbol_mapping.json') as f:
        mapping = json.load(f)

    reverse = {}
    for symbol, aliases in mapping.items():
        for alias in aliases:
            reverse[alias] = symbol
    symbol = reverse.get(company_name.lower())  # → "TCS"
    print(symbol)
    return symbol

def gemini_fetch(symbol: str, api=api_key) -> str:
    try:
        client = genai.Client(api_key=api)
    except Exception as e:
        logger.error(f" [Gemini] API key configuration error: {e}")
        return f"Gemini API error: {e}"

    today = date.today().strftime("%d %B %Y")

    grounding_tool = types.Tool(
        google_search=types.GoogleSearch()
    )

    config = types.GenerateContentConfig(
        tools=[grounding_tool]
    )
    prompt = f"""You are a financial news researcher for Indian stock markets.
        Today's date is {today}.

        Search for the LATEST news TODAY about {company_name} ({symbol}.NS) listed on NSE India.

        Find and return ALL of the following if available:
        - Earnings results or financial announcements
        - Management changes or leadership news
        - Regulatory news, SEBI actions, or government policy impact
        - Analyst upgrades, downgrades, or target price changes
        - Major business deals, partnerships, contracts, or acquisitions
        - Broader sector news that directly affects this stock
        - Any significant price movements and the stated reason

        IMPORTANT RULES:
        - Only include news from the last 24 hours
        - Do NOT summarise — return full details of each story
        - Include the source publication name for each item
        - If you find no news today, explicitly say "No significant news found today for {company_name}"
        - Do not fabricate or guess news items

        In last give a paragraph including just the news about {company_name} in last 24 hrs, this is very important, if no such news found explicitly say no special news about {company_name} in last 24 hrs.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config=config,
        )

        # With search grounding, text lives here
        raw_text = response.text
        logger.info(f"[Gemini] Got {len(raw_text)} chars for {symbol}")
        with open("storage/gemini_data_extract.json", "w") as f:
            json.dump({
                "data1": raw_text,
            }, f, indent=2)
        return raw_text
    except Exception as e:
        logger.error(f"[Gemini] Failed for {symbol}: {e}")
        return f"GEMINI_ERROR: {str(e)}"
    
x=fetch_symbol(company_name)
print(gemini_fetch(x))