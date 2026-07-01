import os
from dotenv import load_dotenv

load_dotenv()

COMPANY = os.getenv("COMPANY", "NVIDIA")
MAX_DOCUMENTS = int(os.getenv("MAX_DOCUMENTS", 1200))

RAW_DATA_PATH = "data/raw/raw_documents.json"

NEWS_RSS_FEEDS = [
    f"https://news.google.com/rss/search?q={COMPANY}+AI+chips+business",
    f"https://news.google.com/rss/search?q={COMPANY}+data+center+GPU",
    f"https://news.google.com/rss/search?q={COMPANY}+competitors+AMD+Intel",
]

COMPANY_RSS_FEEDS = [
    "https://nvidianews.nvidia.com/releases.xml"
]

INDUSTRY_RSS_FEEDS = [
    "https://www.theverge.com/rss/index.xml",
    "https://techcrunch.com/feed/",
    "https://www.tomshardware.com/feeds/all",
]

REDDIT_URLS = [
    "https://www.reddit.com/r/nvidia/new.json?limit=50",
    "https://www.reddit.com/r/hardware/new.json?limit=50",
    "https://www.reddit.com/r/MachineLearning/new.json?limit=50",
]

CLEANED_DATA_PATH = "data/processed/cleaned_documents.json"
DEDUPLICATED_DATA_PATH = "data/processed/deduplicated_documents.json"
CHUNKS_DATA_PATH = "data/processed/chunks.json"

CHROMA_DB_PATH = "database/chroma_db"
COLLECTION_NAME = "strategic_intelligence"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

OPPORTUNITIES_PATH = "data/outputs/opportunities.json"
RISKS_PATH = "data/outputs/risks.json"
TRENDS_PATH = "data/outputs/trends.json"

RECOMMENDATIONS_PATH = "data/outputs/recommendations.json"
CEO_BRIEFING_PATH = "data/outputs/ceo_briefing.txt"

LLM_MODEL = "mistral:latest"

