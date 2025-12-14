#!/usr/bin/env python3
"""
fetch.py - Fast parallel Pokemon data fetcher with comprehensive logging
Uses ThreadPoolExecutor for concurrent API requests (10-20x faster)
"""
import requests
from pymongo import MongoClient, UpdateOne
from dotenv import load_dotenv
import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Optional, List

# Setup detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise SystemExit("MONGO_URI not set in .env")

# API endpoints
POKEAPI_LIST = "https://pokeapi.co/api/v2/pokemon?limit={limit}&offset={offset}"

# Configure concurrent requests (adjust based on your needs)
MAX_WORKERS = 20  # Number of parallel requests
REQUEST_TIMEOUT = 15  # Seconds

def fetch_with_retry(url: str, max_retries: int = 3) -> Optional[Dict]:
    """Fetch URL with retry logic"""
    for attempt in range(max_retries):
        try:
            r = requests.get(url, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if attempt == max_retries - 1:
                logger.error(f"Failed to fetch {url} after {max_retries} attempts: {e}")
                return None
            logger.warning(f"Retry {attempt + 1}/{max_retries} for {url}")
            time.sleep(1)  # Brief pause before retry
    return None

def fetch_species_flavor(species_url: str) -> str:
    """Fetch English flavor text from species endpoint"""
    try:
        data = fetch_with_retry(species_url)
        if not data:
            return ""
        
        # Find first English flavor text entry
        for entry in data.get("flavor_text_entries", []):
            if entry.get("language", {}).get("name") == "en":
                text = entry.get("flavor_text", "")
                # Clean up whitespace and special characters
                text = text.replace("\n", " ").replace("\x0c", " ").strip()
                return text
    except Exception as e:
        logger.debug(f"Error fetching species flavor: {e}")
    return ""

def fetch_pokemon_details(entry: Dict) -> Optional[Dict]:
    """Fetch complete details for a single Pokemon (detail + species)"""
    name = entry.get("name", "unknown")
    url = entry.get("url", "")
    
    try:
        # Fetch main Pokemon details
        detail = fetch_with_retry(url)
        if not detail:
            logger.error(f"✗ Failed to fetch details for {name}")
            return None
        
        pokemon_id = detail.get("id")
        
        # Fetch species information for description
        species_url = detail.get("species", {}).get("url")
        species_text = ""
        if species_url:
            species_text = fetch_species_flavor(species_url)
        
        # Map and transform the data
        mapped = map_pokemon(detail, species_text)
        logger.debug(f"✓ Fetched #{pokemon_id}: {name}")
        return mapped
        
    except Exception as e:
        logger.error(f"✗ Error processing {name}: {e}")
        return None

def map_pokemon(detail_json: Dict, species_text: str = "") -> Dict:
    """Transform Pokemon API response to our schema"""
    # Extract stats into a dict
    stats_obj = {}
    for s in detail_json.get("stats", []):
        stats_obj[s["stat"]["name"]] = s["base_stat"]
    
    return {
        "id": detail_json.get("id"),
        "name": detail_json.get("name"),
        "height": detail_json.get("height"),
        "weight": detail_json.get("weight"),
        "types": [t["type"]["name"] for t in detail_json.get("types", [])],
        "abilities": [a["ability"]["name"] for a in detail_json.get("abilities", [])],
        "sprites": detail_json.get("sprites", {}),
        "stats": {
            "hp": stats_obj.get("hp", 0),
            "attack": stats_obj.get("attack", 0),
            "defense": stats_obj.get("defense", 0),
            "special-attack": stats_obj.get("special-attack", 0),
            "special-defense": stats_obj.get("special-defense", 0),
            "speed": stats_obj.get("speed", 0)
        },
        "description": species_text,
        "insertedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }

def fetch_pokemon_list(limit: int, offset: int) -> List[Dict]:
    """Fetch list of Pokemon from API"""
    url = POKEAPI_LIST.format(limit=limit, offset=offset)
    data = fetch_with_retry(url)
    if data:
        return data.get("results", [])
    return []

def run_etl(batch_size: int = 100):
    """Main ETL process with parallel fetching"""
    logger.info("=" * 60)
    logger.info("STARTING POKEMON ETL PIPELINE")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Connect to MongoDB
    logger.info(f"Connecting to MongoDB...")
    client = MongoClient(MONGO_URI)
    db = client.get_database("pokedex")
    col = db.get_collection("pokemon")
    
    # Get total count
    logger.info("Fetching Pokemon count from API...")
    initial_data = fetch_with_retry(POKEAPI_LIST.format(limit=1, offset=0))
    if not initial_data:
        logger.error("Failed to fetch initial Pokemon list")
        return
    
    total = initial_data.get("count", 0)
    logger.info(f"✓ Total Pokemon to fetch: {total}")
    logger.info(f"✓ Batch size: {batch_size}")
    logger.info(f"✓ Max concurrent workers: {MAX_WORKERS}")
    logger.info("-" * 60)
    
    total_fetched = 0
    total_upserted = 0
    total_errors = 0
    
    # Process in batches
    for offset in range(0, total, batch_size):
        batch_start = time.time()
        batch_num = (offset // batch_size) + 1
        total_batches = (total + batch_size - 1) // batch_size
        
        logger.info(f"\n📦 BATCH {batch_num}/{total_batches} (offset {offset})")
        
        # Fetch list of Pokemon for this batch
        pokemon_list = fetch_pokemon_list(batch_size, offset)
        logger.info(f"  → Fetching details for {len(pokemon_list)} Pokemon...")
        
        # Fetch details in parallel using ThreadPoolExecutor
        detail_docs = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all fetch tasks
            future_to_pokemon = {
                executor.submit(fetch_pokemon_details, entry): entry 
                for entry in pokemon_list
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_pokemon):
                result = future.result()
                if result:
                    detail_docs.append(result)
                    total_fetched += 1
                else:
                    total_errors += 1
        
        logger.info(f"  ✓ Fetched {len(detail_docs)}/{len(pokemon_list)} Pokemon successfully")
        
        # Bulk upsert to MongoDB
        if detail_docs:
            try:
                ops = [
                    UpdateOne({"id": doc["id"]}, {"$set": doc}, upsert=True)
                    for doc in detail_docs
                ]
                result = col.bulk_write(ops, ordered=False)
                
                upserted = len(result.upserted_ids) if result.upserted_ids else 0
                matched = result.matched_count
                total_upserted += upserted
                
                logger.info(f"  ✓ MongoDB: {matched} updated, {upserted} inserted")
                
            except Exception as e:
                logger.error(f"  ✗ Bulk write error: {e}")
                total_errors += len(detail_docs)
        
        batch_time = time.time() - batch_start
        logger.info(f"  ⏱ Batch completed in {batch_time:.2f}s")
        
        # Progress update
        progress = ((offset + batch_size) / total) * 100
        logger.info(f"  📊 Overall progress: {min(progress, 100):.1f}%")
    
    # Final summary
    total_time = time.time() - start_time
    logger.info("\n" + "=" * 60)
    logger.info("ETL PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"✓ Total Pokemon fetched: {total_fetched}")
    logger.info(f"✓ Total upserted to DB: {total_upserted}")
    logger.info(f"✗ Total errors: {total_errors}")
    logger.info(f"⏱ Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    logger.info(f"⚡ Average speed: {total_fetched/(total_time/60):.1f} Pokemon/minute")
    logger.info("=" * 60)
    
    # Verify final count in database
    final_count = col.count_documents({})
    logger.info(f"\n📊 Final database count: {final_count} Pokemon")
    
    client.close()
    logger.info("✓ MongoDB connection closed")

if __name__ == "__main__":
    run_etl(batch_size=100)