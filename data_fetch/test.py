from google import genai
from google import genai
from google.genai import types
from datetime import date
import logging
import json

company_name = 'suzlon'
with open(r'D:\Advanced AI Programming\Trade helper\INVEX AI\news_agent\share_name_to_symbol_mapping.json') as f:
    mapping = json.load(f)

reverse = {}
for symbol, aliases in mapping.items():
    for alias in aliases:
        reverse[alias] = symbol
symbol = reverse.get(company_name.lower())
client = genai.Client(api_key="AIzaSyA-SKO-G9M2h9Z79KDUk6E2S2Vcc3wgSEs")

grounding_tool = types.Tool(
    google_search=types.GoogleSearch()
)

config = types.GenerateContentConfig(
    tools=[grounding_tool]
)

today = date.today().strftime("%d %B %Y")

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
"""

response = client.models.generate_content(
    model="gemini-2.5-flash-lite",
    contents=prompt,
    config=config,
)

print(response.text)