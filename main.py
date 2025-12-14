"""
Pokemon Search API (text + Gemini-powered semantic search)
"""
from functools import lru_cache
from typing import Optional, List, Dict, Any, Tuple
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient, ASCENDING, TEXT
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import numpy as np
import google.generativeai as genai

# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/embedding-001")

if not MONGO_URI:
    raise SystemExit("MONGO_URI not set in .env")

SEMANTIC_AVAILABLE = bool(GEMINI_API_KEY)
if SEMANTIC_AVAILABLE:
    genai.configure(api_key=GEMINI_API_KEY)

# -----------------------------------------------------------------------------
# FastAPI setup
# -----------------------------------------------------------------------------
app = FastAPI(
    title="Pokemon Search API",
    description="Pokemon search with text and Gemini semantic search",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Database
# -----------------------------------------------------------------------------
try:
    client = MongoClient(
        MONGO_URI,
        tls=True,
        tlsAllowInvalidCertificates=True,  # For local/dev self-signed certs
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=10000,
        socketTimeoutMS=10000,
    )
    client.admin.command("ping")
    db = client.get_database("pokedex")
    collection = db.get_collection("pokemon")
    print("✓ MongoDB connected successfully")
except Exception as e:
    print(f"✗ MongoDB connection failed: {e}")
    raise SystemExit(f"Cannot connect to MongoDB: {e}")

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
class PokemonStats(BaseModel):
    hp: int
    attack: int
    defense: int
    special_attack: int = Field(alias="special-attack")
    special_defense: int = Field(alias="special-defense")
    speed: int

    class Config:
        populate_by_name = True


class Pokemon(BaseModel):
    id: int
    name: str
    height: int
    weight: int
    types: List[str]
    abilities: List[str]
    stats: PokemonStats
    description: str
    sprites: Dict[str, Any] = {}
    similarity_score: Optional[float] = None


class SearchFilters(BaseModel):
    types: Optional[List[str]] = None
    abilities: Optional[List[str]] = None
    min_hp: Optional[int] = None
    max_hp: Optional[int] = None
    min_attack: Optional[int] = None
    max_attack: Optional[int] = None
    min_defense: Optional[int] = None
    max_defense: Optional[int] = None
    min_speed: Optional[int] = None
    max_speed: Optional[int] = None
    min_weight: Optional[int] = None
    max_weight: Optional[int] = None
    min_height: Optional[int] = None
    max_height: Optional[int] = None


class SearchRequest(BaseModel):
    query: Optional[str] = None
    search_type: str = "text"  # "text", "semantic", "hybrid"
    filters: Optional[SearchFilters] = None
    sort_by: str = "id"
    sort_order: str = "asc"
    limit: int = 20
    offset: int = 0


class SearchResponse(BaseModel):
    total: int
    results: List[Pokemon]
    page: int
    total_pages: int
    search_type: str


class PaginatedResponse(BaseModel):
    total: int
    results: List[Pokemon]
    page: int
    total_pages: int


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def clean_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(doc)
    cleaned.pop("_id", None)
    return cleaned


def build_filter_query(filters: Optional[SearchFilters]) -> Dict:
    query: Dict[str, Any] = {}
    if not filters:
        return query

    if filters.types:
        query["types"] = {"$in": filters.types}
    if filters.abilities:
        query["abilities"] = {"$in": filters.abilities}

    if filters.min_hp is not None:
        query["stats.hp"] = {"$gte": filters.min_hp}
    if filters.max_hp is not None:
        query.setdefault("stats.hp", {})["$lte"] = filters.max_hp

    if filters.min_attack is not None:
        query["stats.attack"] = {"$gte": filters.min_attack}
    if filters.max_attack is not None:
        query.setdefault("stats.attack", {})["$lte"] = filters.max_attack

    if filters.min_defense is not None:
        query["stats.defense"] = {"$gte": filters.min_defense}
    if filters.max_defense is not None:
        query.setdefault("stats.defense", {})["$lte"] = filters.max_defense

    if filters.min_speed is not None:
        query["stats.speed"] = {"$gte": filters.min_speed}
    if filters.max_speed is not None:
        query.setdefault("stats.speed", {})["$lte"] = filters.max_speed

    if filters.min_weight is not None:
        query["weight"] = {"$gte": filters.min_weight}
    if filters.max_weight is not None:
        query.setdefault("weight", {})["$lte"] = filters.max_weight

    if filters.min_height is not None:
        query["height"] = {"$gte": filters.min_height}
    if filters.max_height is not None:
        query.setdefault("height", {})["$lte"] = filters.max_height

    return query


@lru_cache(maxsize=1)
def embedding_model_name() -> str:
    if not SEMANTIC_AVAILABLE:
        raise RuntimeError("Gemini API key not configured; semantic search unavailable.")
    return GEMINI_EMBED_MODEL


def embed_text(text: str) -> List[float]:
    model_name = embedding_model_name()
    response = genai.embed_content(
        model=model_name,
        content=text,
        task_type="semantic_similarity",
    )
    embedding = response.get("embedding")
    if not embedding:
        raise RuntimeError("Gemini returned no embedding")
    return embedding


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-10
    return float(np.dot(vec_a, vec_b) / denom)


def text_search(request: SearchRequest) -> Tuple[List[Dict[str, Any]], int]:
    base_query = build_filter_query(request.filters)

    if request.query:
        base_query["$text"] = {"$search": request.query}
        cursor = collection.find(base_query, {"score": {"$meta": "textScore"}})
        cursor = cursor.sort([("score", {"$meta": "textScore"})])
    else:
        cursor = collection.find(base_query)
        sort_direction = 1 if request.sort_order == "asc" else -1
        cursor = cursor.sort([(request.sort_by, sort_direction)])

    total = collection.count_documents(base_query)
    results = [clean_doc(doc) for doc in cursor.skip(request.offset).limit(request.limit)]
    return results, total


embedding_cache: Dict[int, List[float]] = {}


def ensure_doc_embedding(doc: Dict[str, Any]) -> Optional[np.ndarray]:
    if not SEMANTIC_AVAILABLE:
        return None

    doc_id = doc.get("id")
    if doc_id in embedding_cache:
        return np.array(embedding_cache[doc_id])

    existing = doc.get("embedding")
    if existing:
        embedding_cache[doc_id] = existing
        return np.array(existing)

    text = f"{doc.get('name', '')} {' '.join(doc.get('types', []))} {doc.get('description', '')}"
    embedding = embed_text(text)
    embedding_cache[doc_id] = embedding

    try:
        if "_id" in doc:
            collection.update_one({"_id": doc["_id"]}, {"$set": {"embedding": embedding}})
    except Exception as e:
        print(f"Warning: failed to persist embedding for id {doc_id}: {e}")

    return np.array(embedding)


def semantic_search(request: SearchRequest) -> Tuple[List[Dict[str, Any]], int]:
    if not SEMANTIC_AVAILABLE:
        raise HTTPException(
            status_code=501,
            detail="Semantic search not available. Set GEMINI_API_KEY to enable.",
        )
    if not request.query:
        return [], 0

    base_query = build_filter_query(request.filters)
    docs = list(collection.find(base_query))
    if not docs:
        return [], 0

    query_vec = np.array(embed_text(request.query))
    scored: List[Dict[str, Any]] = []

    for doc in docs:
        doc_vec = ensure_doc_embedding(doc)
        if doc_vec is None:
            continue
        score = cosine_similarity(query_vec, doc_vec)
        doc_clean = clean_doc(doc)
        doc_clean["similarity_score"] = score
        scored.append(doc_clean)

    scored.sort(key=lambda d: d.get("similarity_score", 0.0), reverse=True)
    total = len(scored)
    return scored[request.offset : request.offset + request.limit], total


def hybrid_search(request: SearchRequest) -> Tuple[List[Dict[str, Any]], int]:
    semantic_results, semantic_total = semantic_search(request)
    text_results, text_total = text_search(request)

    merged: Dict[int, Dict[str, Any]] = {}
    for doc in semantic_results + text_results:
        merged.setdefault(doc["id"], doc)

    merged_list = list(merged.values())
    total = len(merged_list)
    return merged_list[request.offset : request.offset + request.limit], total


# -----------------------------------------------------------------------------
# Startup
# -----------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    try:
        collection.create_index(
            [("name", TEXT), ("types", TEXT), ("abilities", TEXT), ("description", TEXT)]
        )
        collection.create_index([("id", ASCENDING)], unique=True)
        collection.create_index([("types", ASCENDING)])
        collection.create_index([("abilities", ASCENDING)])
        print("✓ Indexes created/verified")
    except Exception as e:
        print(f"Warning: Index creation issue: {e}")


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/search", response_model=SearchResponse)
async def search_pokemon(request: SearchRequest):
    try:
        if request.search_type == "semantic":
            results, total = semantic_search(request)
        elif request.search_type == "hybrid":
            results, total = hybrid_search(request)
        elif request.search_type == "text":
            results, total = text_search(request)
        else:
            raise HTTPException(status_code=400, detail="Invalid search_type")

        total_pages = (total + request.limit - 1) // request.limit if request.limit else 1
        page = (request.offset // request.limit) + 1 if request.limit else 1

        return SearchResponse(
            total=total,
            results=results,
            page=page,
            total_pages=total_pages,
            search_type=request.search_type,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/pokemon/{pokemon_id}", response_model=Pokemon)
async def get_pokemon_by_id(pokemon_id: int):
    pokemon = collection.find_one({"id": pokemon_id})
    if not pokemon:
        raise HTTPException(status_code=404, detail=f"Pokemon with ID {pokemon_id} not found")
    return clean_doc(pokemon)


@app.get("/api/pokemon", response_model=PaginatedResponse)
async def get_all_pokemon(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    sort_by: str = Query("id"),
    sort_order: str = Query("asc", pattern="^(asc|desc)$"),
):
    sort_direction = 1 if sort_order == "asc" else -1
    cursor = collection.find({}).sort([(sort_by, sort_direction)])
    total = collection.count_documents({})
    results = [clean_doc(doc) for doc in cursor.skip(offset).limit(limit)]

    total_pages = (total + limit - 1) // limit
    page = (offset // limit) + 1

    return PaginatedResponse(total=total, results=results, page=page, total_pages=total_pages)


@app.get("/api/types", response_model=Dict[str, List[str]])
async def get_types():
    types = collection.distinct("types")
    return {"types": sorted(types)}


@app.get("/api/abilities", response_model=Dict[str, List[str]])
async def get_abilities():
    abilities = collection.distinct("abilities")
    return {"abilities": sorted(abilities)}


@app.post("/api/pokemon/filter", response_model=PaginatedResponse)
async def filter_pokemon(
    filters: SearchFilters,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    sort_by: str = Query("id"),
    sort_order: str = Query("asc", pattern="^(asc|desc)$"),
):
    query = build_filter_query(filters)
    sort_direction = 1 if sort_order == "asc" else -1

    cursor = collection.find(query).sort([(sort_by, sort_direction)])
    total = collection.count_documents(query)
    results = [clean_doc(doc) for doc in cursor.skip(offset).limit(limit)]

    total_pages = (total + limit - 1) // limit
    page = (offset // limit) + 1

    return PaginatedResponse(total=total, results=results, page=page, total_pages=total_pages)


@app.get("/api/pokemon/type/{type_name}", response_model=PaginatedResponse)
async def get_pokemon_by_type(
    type_name: str,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    query = {"types": type_name.lower()}
    cursor = collection.find(query).sort([("id", 1)])
    total = collection.count_documents(query)
    results = [clean_doc(doc) for doc in cursor.skip(offset).limit(limit)]

    total_pages = (total + limit - 1) // limit
    page = (offset // limit) + 1

    return PaginatedResponse(total=total, results=results, page=page, total_pages=total_pages)


@app.get("/api/stats/summary")
async def get_stats_summary():
    pipeline = [
        {
            "$group": {
                "_id": None,
                "min_hp": {"$min": "$stats.hp"},
                "max_hp": {"$max": "$stats.hp"},
                "avg_hp": {"$avg": "$stats.hp"},
                "min_attack": {"$min": "$stats.attack"},
                "max_attack": {"$max": "$stats.attack"},
                "avg_attack": {"$avg": "$stats.attack"},
                "min_defense": {"$min": "$stats.defense"},
                "max_defense": {"$max": "$stats.defense"},
                "avg_defense": {"$avg": "$stats.defense"},
                "min_speed": {"$min": "$stats.speed"},
                "max_speed": {"$max": "$stats.speed"},
                "avg_speed": {"$avg": "$stats.speed"},
                "min_weight": {"$min": "$weight"},
                "max_weight": {"$max": "$weight"},
                "avg_weight": {"$avg": "$weight"},
                "min_height": {"$min": "$height"},
                "max_height": {"$max": "$height"},
                "avg_height": {"$avg": "$height"},
            }
        }
    ]

    result = list(collection.aggregate(pipeline))
    if not result:
        raise HTTPException(status_code=404, detail="No stats found")

    stats = result[0]
    stats.pop("_id", None)

    return {
        "hp": {"min": stats["min_hp"], "max": stats["max_hp"], "avg": round(stats["avg_hp"], 2)},
        "attack": {"min": stats["min_attack"], "max": stats["max_attack"], "avg": round(stats["avg_attack"], 2)},
        "defense": {"min": stats["min_defense"], "max": stats["max_defense"], "avg": round(stats["avg_defense"], 2)},
        "speed": {"min": stats["min_speed"], "max": stats["max_speed"], "avg": round(stats["avg_speed"], 2)},
        "weight": {"min": stats["min_weight"], "max": stats["max_weight"], "avg": round(stats["avg_weight"], 2)},
        "height": {"min": stats["min_height"], "max": stats["max_height"], "avg": round(stats["avg_height"], 2)},
    }


@app.get("/api/search/autocomplete")
async def autocomplete(q: str = Query(..., min_length=1)):
    query = {"name": {"$regex": f"^{q}", "$options": "i"}}
    results = list(collection.find(query, {"id": 1, "name": 1, "types": 1}).limit(10))
    return {"suggestions": [clean_doc(doc) for doc in results]}


@app.get("/")
async def root():
    return {
        "message": "Pokemon Search API",
        "status": "running",
        "semantic": "enabled" if SEMANTIC_AVAILABLE else "disabled",
        "endpoints": {
            "search": "POST /api/search (text | semantic | hybrid)",
            "get_pokemon": "GET /api/pokemon/{id}",
            "list_pokemon": "GET /api/pokemon",
            "get_types": "GET /api/types",
            "get_abilities": "GET /api/abilities",
            "filter": "POST /api/pokemon/filter",
            "by_type": "GET /api/pokemon/type/{type}",
            "stats": "GET /api/stats/summary",
            "autocomplete": "GET /api/search/autocomplete",
        },
    }


@app.get("/health")
async def health_check():
    try:
        collection.find_one()
        return {"status": "healthy", "database": "connected", "semantic": SEMANTIC_AVAILABLE}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)




##Run it using this command 
# uvicorn main:app --reload --host 0.0.0.0 --port 8000

### frontend 
# npm i 
# npm run dev