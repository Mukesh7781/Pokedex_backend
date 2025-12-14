# create_indexes.py
from pymongo import MongoClient, DESCENDING
from dotenv import load_dotenv
import os

load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise SystemExit("MONGO_URI not set in .env")

client = MongoClient(MONGO_URI)
db = client.get_database("pokedex")
col = db.get_collection("pokemon")

# create indexes
print("Creating indexes...")
col.create_index([("name", "text"), ("types", "text"), ("abilities", "text"), ("description", "text")], name="text_idx")
col.create_index([("id", DESCENDING)], unique=True, name="id_idx")
col.create_index([("types", 1)], name="types_idx")

print("Indexes created. Collection 'pokemon' ready.")
client.close()
