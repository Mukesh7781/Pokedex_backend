#!/usr/bin/env python3
"""
shread.py - Clears the entire pokemon collection from MongoDB
"""
from pymongo import MongoClient
from dotenv import load_dotenv
import os
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def clear_collection():
    """Delete all documents from the pokemon collection"""
    logger.info("=" * 60)
    logger.info("STARTING COLLECTION CLEANUP")
    logger.info("=" * 60)
    
    # Load environment variables
    load_dotenv()
    MONGO_URI = os.getenv("MONGO_URI")
    
    if not MONGO_URI:
        logger.error("MONGO_URI not set in .env file")
        raise SystemExit("MONGO_URI not set in .env")
    
    logger.info(f"Connecting to MongoDB...")
    
    try:
        # Connect to MongoDB
        client = MongoClient(MONGO_URI)
        db = client.get_database("pokedex")
        col = db.get_collection("pokemon")
        
        # Get count before deletion
        count_before = col.count_documents({})
        logger.info(f"Documents in collection before cleanup: {count_before}")
        
        if count_before == 0:
            logger.info("Collection is already empty. Nothing to delete.")
            client.close()
            return
        
        # Confirm deletion
        logger.warning(f"About to delete {count_before} documents from 'pokemon' collection")
        
        # Delete all documents
        result = col.delete_many({})
        logger.info(f"✓ Successfully deleted {result.deleted_count} documents")
        
        # Verify deletion
        count_after = col.count_documents({})
        logger.info(f"Documents remaining in collection: {count_after}")
        
        if count_after == 0:
            logger.info("✓ Collection successfully cleared!")
        else:
            logger.warning(f"⚠ Warning: {count_after} documents still remain")
        
        client.close()
        logger.info("MongoDB connection closed")
        
    except Exception as e:
        logger.error(f"✗ Error during cleanup: {e}")
        raise
    
    logger.info("=" * 60)
    logger.info("CLEANUP COMPLETE")
    logger.info("=" * 60)

if __name__ == "__main__":
    clear_collection()