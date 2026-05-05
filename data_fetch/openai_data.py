from openai import OpenAI
from datetime import date
import logging
import json 
from config import OPENAI_API_KEY

logger = logging.getLogger(__name__)

api = OPENAI_API_KEY

company_name = 'dlf'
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

def gather_gpt(symbol: str, api_key=api) -> str:
    """
    Fetch latest news for a stock using GPT-4o + Bing Search.

    Args:
        symbol       : NSE ticker e.g. "TCS"
        company_name : Full name e.g. "Tata Consultancy Services"
        api_key      : OpenAI API key

    Returns:
        Raw text string with all news found, or error message string.
    """
    client = OpenAI(api_key=api_key)
    today  = date.today().strftime("%d %B %Y")

    prompt =f"""You are a financial news researcher for Indian stock markets.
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
        - Any sort of statement by any financial institution or financial experts
        - Any statement or action by stakeholders and large investors

        IMPORTANT RULES:
        - Only include news from the last 24 hours
        - Do NOT summarise — return full details of each story
        - Include the source publication name for each item
        - If you find no news today, explicitly say "No significant news found today for {company_name}"
        - Do not fabricate or guess news items

        In last give a paragraph including just the news about {company_name} in last 24 hrs, this is very important, if no such news found explicitly say no special news about {company_name} in last 24 hrs.
    """.strip()

    prompt2 = f"""
        You are a financial news researcher for Indian stock markets.
        Today's date is {today}.

        Search for the LATEST news of last 1 week about {company_name} ({symbol}.NS) listed on NSE India.

        Find and return ALL of the following if available:
        - Earnings results or financial announcements
        - Management changes or leadership news
        - Regulatory news, SEBI actions, or government policy impact
        - Analyst upgrades, downgrades, or target price changes
        - Major business deals, partnerships, contracts, or acquisitions
        - Broader sector news that directly affects this stock
        - Any significant price movements and the stated reason
        - Any sort of statement by any financial institution or financial experts
        - Any statement or action by stakeholders and large investors

        IMPORTANT RULES:
        - Only include news from the last 1 week (7 days)
        - Do NOT summarise — return full details of each story
        - Include the source publication name for each item
        - Must find the news
        - Do not fabricate or guess news items


 """.strip()
    
    try:
        response = client.responses.create(
            model="gpt-4o",
            tools=[{"type": "web_search_preview"}],
            input=prompt,
        )
        response2 = client.responses.create(
            model="gpt-4o",
            tools=[{"type": "web_search_preview"}],
            input=prompt2,
        )
        # Extract text from response
        raw_text = ""
        for block in response.output:
            if hasattr(block, "content"):
                for part in block.content:
                    if hasattr(part, "text"):
                        raw_text += part.text

        if not raw_text:
            raw_text = str(response.output)

        raw_text_2 = ""
        for block in response2.output:
            if hasattr(block, "content"):
                for part in block.content:
                    if hasattr(part, "text"):
                        raw_text_2 += part.text

        if not raw_text_2:
            raw_text_2 = str(response.output)
        

        logger.info(f"[GPT-4o] Got {len(raw_text_2)} chars for {symbol}")

        with open("storage/openai_data_extract.json", "w") as f:
            json.dump({
                "data1": raw_text,
                "data2": raw_text_2
            }, f, indent=2)
        return raw_text, raw_text_2
    except Exception as e:
        logger.error(f"[GPT-4o] Failed for {symbol}: {e}")
        return f"GPT_ERROR: {str(e)}"
