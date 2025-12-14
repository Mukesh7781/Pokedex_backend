from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()
client = MongoClient(os.getenv("MONGO_URI"))
db = client.get_database("pokedex")
col = db.get_collection("pokemon")
# print(col.count_documents({}))
print(col.find_one({"name":"bulbasaur"}))
client.close()

