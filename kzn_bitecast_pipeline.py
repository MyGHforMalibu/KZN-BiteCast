import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional
import requests
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. KZN Coastal Nodes with Local Aliases / Nicknames
# ---------------------------------------------------------------------------
KZN_SPOTS = [
    {
        "name": "Sodwana Bay / Mapelane",
        "lat": -27.54, "lng": 32.68,
        "aliases": ["sodwana", "mapelane", "st lucia", "cape vidal", "kosi"],
        "primary": ["Kingfish", "Couta"],
    },
    {
        "name": "Richards Bay (Naval Island)",
        "lat": -28.80, "lng": 32.09,
        "aliases": ["richards bay", "naval island", "alkantstrand", "mtunzini"],
        "primary": ["Kob", "Kingfish", "Garrick"],
    },
    {
        "name": "Ballito / Salt Rock",
        "lat": -29.53, "lng": 31.22,
        "aliases": ["ballito", "salt rock", "shakas rock", "tongaat", "umdloti", "zinckwazi"],
        "primary": ["Shad", "Bronze Bream"],
    },
    {
        "name": "Durban (Blue Lagoon & Piers)",
        "lat": -29.81, "lng": 31.04,
        "aliases": ["durban", "blue lagoon", "umhlanga", "north pier", "south pier", "bluff", "ushaka"],
        "primary": ["Garrick", "Shad", "Kob"],
    },
    {
        "name": "Amanzimtoti / Winkelspruit",
        "lat": -30.08, "lng": 30.86,
        "aliases": ["winkelspruit", "winkle", "amanzimtoti", "toti", "warner beach", "warners", "doonside", "illovo"],
        "primary": ["Shad", "Garrick", "Kob"],
    },
    {
        "name": "Aliwal Shoal / Umkomaas",
        "lat": -30.26, "lng": 30.82,
        "aliases": ["umkomaas", "aliwal", "widenham", "clansthal", "scottburgh", "umkomaas mouth"],
        "primary": ["Couta", "Kingfish", "Shad"],
    },
    {
        "name": "Margate / Port Edward",
        "lat": -31.05, "lng": 30.22,
        "aliases": ["margate", "port edward", "port shepstone", "hibberdene", "shelly beach", "uvongo", "ramsgate", "southbroom"],
        "primary": ["Shad", "Garrick", "Bronze Bream"],
    },
]

# ---------------------------------------------------------------------------
# 2. Structured Schema for Social Media Extraction (Gemini)
# ---------------------------------------------------------------------------
class ExtractedReport(BaseModel):
    category: Literal["Catch", "Shoal", "Wildlife"] = Field(
        description="Classify as 'Catch' (edible/game fish landed), 'Shoal' (sardines, red-eye, mackerel, baitfish, diving gannets, seine nets), or 'Wildlife' (whales, dolphins, sharks, non-edibles)."
    )
    location: str = Field(description="Normalized KZN spot or town mentioned, e.g., 'Winkelspruit', 'Umkomaas'.")
    species: List[str] = Field(description="Fish or marine animal species mentioned.")
    bait_or_lure: Optional[str] = Field(default=None, description="Bait or lure mentioned, if any.")
    summary: str = Field(description="Concise 1-sentence summary of the report.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score based on clarity of the post.")


class SocialBatchExtraction(BaseModel):
    reports: List[ExtractedReport]


# ---------------------------------------------------------------------------
# 3. Live Ingestion: YouTube Data API v3 + Local RSS Feeds
# ---------------------------------------------------------------------------
def fetch_youtube_reports(api_key: str, query: str = "KZN fishing OR Umkomaas OR Kingfisher report OR Durban Fishing OR Blue Lagoon OR KZN Shad Run OR Winkelspruit OR sardine run", hours_back: int = 48) -> List[str]:
    published_after = (datetime.now(timezone.utc) - timedelta(hours=hours_back)).strftime("%Y-%m-%dT%H:%M:%SZ")
    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "order": "date",
        "publishedAfter": published_after,
        "maxResults": 15,
        "key": api_key,
    }
    res = requests.get(url, params=params, timeout=15)
    if res.status_code != 200:
        print(f"YouTube API warning ({res.status_code}): {res.text[:150]}")
        return []

    posts = []
    for item in res.json().get("items", []):
        snip = item.get("snippet", {})
        posts.append(f"YouTube ({snip.get('channelTitle', '')}): {snip.get('title', '')} — {snip.get('description', '')}")
    return posts


def fetch_rss_reports(feed_urls: List[str]) -> List[str]:
    posts = []
    for url in feed_urls:
        try:
            res = requests.get(url, timeout=12, headers={"User-Agent": "KZNBiteCast/1.0"})
            res.raise_for_status()
            root = ET.fromstring(res.content)
            for item in root.findall(".//item")[:10]:
                title = (item.findtext("title") or "").strip()
                desc = (item.findtext("description") or "").strip()
                posts.append(f"RSS ({url}): {title} — {desc[:300]}")
        except Exception as e:
            print(f"RSS warning for {url}: {e}")
    return posts


# ---------------------------------------------------------------------------
# 4. Fetch Live Marine & Weather Data (Open-Meteo)
# ---------------------------------------------------------------------------
def fetch_spot_conditions(lat: float, lng: float) -> dict:
    marine_url = "https://marine-api.open-meteo.com/v1/marine"
    marine_params = {
        "latitude": lat,
        "longitude": lng,
        "current": ["wave_height", "swell_wave_height", "swell_wave_period", "sea_surface_temperature", "sea_level_height_msl"],
        "timezone": "Africa/Johannesburg",
        "cell_selection": "sea",
    }
    marine_curr = requests.get(marine_url, params=marine_params, timeout=15).json().get("current", {})

    weather_url = "https://api.open-meteo.com/v1/forecast"
    weather_params = {
        "latitude": lat,
        "longitude": lng,
        "current": ["wind_speed_10m", "wind_direction_10m", "surface_pressure"],
        "timezone": "Africa/Johannesburg",
    }
    weather_curr = requests.get(weather_url, params=weather_params, timeout=15).json().get("current", {})

    return {
        "sst_c": marine_curr.get("sea_surface_temperature"),
        "wave_height_m": marine_curr.get("wave_height"),
        "swell_height_m": marine_curr.get("swell_wave_height"),
        "swell_period_s": marine_curr.get("swell_wave_period"),
        "sea_level_msl_m": marine_curr.get("sea_level_height_msl"),
        "wind_kmh": weather_curr.get("wind_speed_10m"),
        "wind_dir_deg": weather_curr.get("wind_direction_10m"),
        "pressure_hpa": weather_curr.get("surface_pressure"),
    }


# ---------------------------------------------------------------------------
# 5. Extract Structured Signals with KZN Slang & Typo Normalization
# ---------------------------------------------------------------------------
def parse_social_posts(raw_posts: List[str]) -> List[dict]:
    if not raw_posts:
        return []

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    joined_posts = "\n---\n".join(raw_posts)

    prompt = (
        "You are a KwaZulu-Natal coastal fishing intelligence parser.\n"
        "Extract every valid fishing catch report, baitfish/sardine shoal sighting, "
        "or whale/dolphin/non-edible marine sighting from these social media posts.\n\n"
        "IMPORTANT — Normalize KZN slang, netter jargon, and common typos:\n"
        "- 'Winkle' = Winkelspruit; 'Warners' = Warner Beach; 'Toti' = Amanzimtoti.\n"
        "- 'Sards', 'pilots', 'seine net', 'crates' = Sardine/bait shoal activity.\n"
        "- 'Elves' / 'elf' = Shad; 'salmon' = Kob; 'leervis' = Garrick.\n"
        "- Common voice-to-text typos like 'Dha's' or 'dhas' should be inferred from context (e.g., Shad/Sardines).\n\n"
        f"{joined_posts}"
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SocialBatchExtraction,
            temperature=0.1,
        ),
    )
    return json.loads(response.text).get("reports", [])

DISCOVERED_FILE = "discovered_spots.json"

class DiscoveredSpot(BaseModel):
    name: str
    lat: float = Field(description="Latitude in decimal degrees (negative for South)")
    lng: float = Field(description="Longitude in decimal degrees (positive for East)")
    aliases: List[str] = Field(default_factory=list)
    primary: List[str] = Field(default_factory=list)

class DiscoveredBatch(BaseModel):
    spots: List[DiscoveredSpot]


def load_discovered_spots() -> List[dict]:
    if not os.path.exists(DISCOVERED_FILE):
        return []
    try:
        with open(DISCOVERED_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def discover_new_spots(reports: List[dict], existing_spots: List[dict]) -> List[dict]:
    # Collect all known names & aliases so we don't duplicate spots
    known_terms = set()
    for s in existing_spots:
        known_terms.add(s["name"].lower())
        for a in s.get("aliases", []):
            known_terms.add(a.lower())

    new_candidates = []
    for r in reports:
        loc = (r.get("location") or "").strip()
        loc_low = loc.lower()
        if not loc or loc_low in {"kzn", "kwazulu-natal", "kwazulu natal"}:
            continue
        if not any(term in loc_low or loc_low in term for term in known_terms):
            new_candidates.append(f"{loc} (species: {', '.join(r.get('species', []))})")

    if not new_candidates:
        return existing_spots

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        "Return approximate coastal surf/launch lat/lng coordinates and target species "
        "ONLY for genuine KwaZulu-Natal coastal fishing spots from this list. "
        "Skip inland towns or non-KZN places (like Knysna or Cape Town).\n\n"
        + "\n".join(new_candidates)
    )

    try:
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DiscoveredBatch,
                temperature=0.0,
            ),
        )
        found = json.loads(res.text).get("spots", [])
    except Exception as e:
        print(f"Auto-discovery skipped due to error: {e}")
        return existing_spots

    saved_extra = load_discovered_spots()
    for sp in found:
        # Sanity check: must be inside the KZN coast bounding box
        if not (-31.3 <= sp["lat"] <= -26.7 and 30.0 <= sp["lng"] <= 33.1):
            continue
        if any(sp["name"].lower() in t or t in sp["name"].lower() for t in known_terms):
            continue
        new_entry = {
            "name": sp["name"],
            "lat": round(sp["lat"], 2),
            "lng": round(sp["lng"], 2),
            "aliases": [a.lower() for a in sp.get("aliases", [])] + [sp["name"].lower()],
            "primary": sp.get("primary", [])[:3] or ["Shad", "Kob"],
        }
        saved_extra.append(new_entry)
        existing_spots.append(new_entry)
        known_terms.add(sp["name"].lower())

    with open(DISCOVERED_FILE, "w", encoding="utf-8") as f:
        json.dump(saved_extra, f, indent=2)

    return existing_spots

# ---------------------------------------------------------------------------
# 6. Calculate Bite Score Using Spot Aliases
# ---------------------------------------------------------------------------
def calculate_bite_score(spot: dict, conditions: dict, reports: List[dict]) -> int:
    score = 50
    swell = conditions.get("swell_height_m") or 1.5
    wind = conditions.get("wind_kmh") or 15.0
    sst = conditions.get("sst_c") or 22.0
    pressure = conditions.get("pressure_hpa") or 1015.0

    if 0.8 <= swell <= 1.6:
        score += 15
    elif swell > 2.5:
        score -= 20

    if wind < 15:
        score += 12
    elif wind > 28:
        score -= 18

    if sst >= 22.0:
        score += 8

    if 1005 <= pressure <= 1014:
        score += 5

    # Match against full spot name AND local aliases
    match_terms = [a.lower() for a in spot.get("aliases", [])] + [spot["name"].lower()]
    for r in reports:
        loc = r.get("location", "").lower()
        if any(term in loc for term in match_terms):
            if r["category"] == "Catch":
                score += 8
            elif r["category"] == "Shoal":
                score += 12

    return max(0, min(100, score))

from apify_client import ApifyClient

def fetch_instagram_reels(apify_token: str, hashtags: List[str], limit: int = 10) -> List[str]:
    posts = []
    try:
        client = ApifyClient(apify_token)
        run_input = {
            "hashtags": hashtags,
            "resultsType": "reels",
            "resultsLimit": limit,
        }
        run = client.actor("apify/instagram-hashtag-scraper").call(run_input=run_input)
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            caption = (item.get("caption") or "").strip()
            url = item.get("url") or ""
            if caption:
                posts.append(f"Instagram Reel ({url}): {caption[:400]}")
    except Exception as e:
        print(f"Instagram warning: {e}")
    return posts


def fetch_tiktok_reels(apify_token: str, hashtags: List[str], limit: int = 10) -> List[str]:
    posts = []
    try:
        client = ApifyClient(apify_token)
        run_input = {
            "hashtags": hashtags,
            "resultsPerPage": limit,
        }
        run = client.actor("clockworks/tiktok-hashtag-scraper").call(run_input=run_input)
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            text = (item.get("text") or "").strip()
            url = item.get("webVideoUrl") or ""
            if text:
                posts.append(f"TikTok ({url}): {text[:400]}")
    except Exception as e:
        print(f"TikTok warning: {e}")
    return posts

# ---------------------------------------------------------------------------
# 7. Main Execution
# ---------------------------------------------------------------------------
def main():
    raw_posts: List[str] = []

    # 1. Fetch live YouTube posts if key is set
    yt_key = os.environ.get("YOUTUBE_API_KEY")
    if yt_key:
        print("Fetching live YouTube KZN fishing reports...")
        raw_posts.extend(fetch_youtube_reports(yt_key))
    else:
        print("No YOUTUBE_API_KEY found; skipping YouTube fetch.")

    # 2. Fetch live RSS feeds (e.g., The Sardine News & The Kingfisher)
    rss_feeds = [
        "https://thesardine.co.za/feed/",
        "https://www.kingfisher.co.za/feed/",
    ]

    # 3. Fetch live Instagram & TikTok KZN fishing reels via Apify if token is set
    apify_token = os.environ.get("APIFY_TOKEN")
    if apify_token:
        kzn_tags = ["kznfishing", "durbanfishing", "southcoastfishing", "sardinerun", "shadseason"]
        print("Fetching live Instagram & TikTok KZN fishing reels...")
        raw_posts.extend(fetch_instagram_reels(apify_token, kzn_tags, limit=10))
        raw_posts.extend(fetch_tiktok_reels(apify_token, kzn_tags, limit=10))
    else:
        print("No APIFY_TOKEN found; skipping Instagram/TikTok fetch.")

    print("Fetching live KZN RSS feeds...")
    raw_posts.extend(fetch_rss_reports(rss_feeds))

    print(f"Parsing {len(raw_posts)} live social/RSS items with Gemini...")
    extracted_reports = parse_social_posts(raw_posts)

    all_spots = list(KZN_SPOTS) + load_discovered_spots()
    all_spots = discover_new_spots(extracted_reports, all_spots)

    print(f"Fetching live Open-Meteo marine & weather conditions for {len(all_spots)} spots...")
    spots_output = []
    for spot in all_spots:
        conditions = fetch_spot_conditions(spot["lat"], spot["lng"])
        bite_score = calculate_bite_score(spot, conditions, extracted_reports)
        spots_output.append({
            "name": spot["name"],
            "lat": spot["lat"],
            "lng": spot["lng"],
            "primary": spot["primary"],
            "score": bite_score,
            "conditions": conditions,
        })

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "spots": spots_output,
        "reports": extracted_reports,
    }

    with open("kzn_dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Done! Exported {len(spots_output)} spots and {len(extracted_reports)} parsed reports to kzn_dashboard_data.json.")


if __name__ == "__main__":
    main()