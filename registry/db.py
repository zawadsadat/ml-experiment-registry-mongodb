"""MongoDB connection helpers."""

from __future__ import annotations

import os

from pymongo import MongoClient
from pymongo.database import Database

DEFAULT_URI = os.environ.get("REGISTRY_MONGO_URI", "mongodb://localhost:27017/?replicaSet=rs0")
DEFAULT_DB = os.environ.get("REGISTRY_DB", "registry")

RUNS = "runs"
EXPERIMENTS = "experiments"
ARTIFACTS = "artifacts"
METHOD_SCHEMAS = "method_schemas"


def get_client(uri: str | None = None) -> MongoClient:
    return MongoClient(uri or DEFAULT_URI, serverSelectionTimeoutMS=5000)


def get_db(uri: str | None = None, name: str | None = None) -> Database:
    return get_client(uri)[name or DEFAULT_DB]


def ping(uri: str | None = None) -> dict:
    """Confirm the server is reachable and report whether it is a replica set."""
    client = get_client(uri)
    client.admin.command("ping")
    hello = client.admin.command("hello")
    return {
        "ok": True,
        "is_replica_set": "setName" in hello,
        "set_name": hello.get("setName"),
        "primary": hello.get("primary"),
        "version": client.server_info()["version"],
    }


def coll_stats(db: Database, collection: str) -> dict:
    """Storage stats for a collection, working across server versions.

    The collStats command is deprecated in favour of the $collStats aggregation
    stage; newer servers may not accept it. Try the stage first and fall back.
    """
    try:
        out = list(db[collection].aggregate([{"$collStats": {"storageStats": {}}}]))
        if out:
            st = out[0].get("storageStats", {})
            return {"size": st.get("size", 0), "indexSizes": st.get("indexSizes", {}),
                    "count": st.get("count", 0), "storageSize": st.get("storageSize", 0)}
    except Exception:
        pass
    raw = db.command("collStats", collection)
    return {"size": raw.get("size", 0), "indexSizes": raw.get("indexSizes", {}),
            "count": raw.get("count", 0), "storageSize": raw.get("storageSize", 0)}
