from __future__ import annotations

import math
import uuid
from enum import Enum
from typing import List, Optional, Literal

import httpx
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

# -----------------------------------------------------------------------------
# FastAPI app + CORS
# -----------------------------------------------------------------------------
app = FastAPI(title="AidLink AI Backend", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*",  # dev-friendly
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
class GeoPoint(BaseModel):
    lat: float
    lng: float

    @field_validator("lat")
    @classmethod
    def _lat_ok(cls, v: float) -> float:
        if not (-90 <= v <= 90):
            raise ValueError("lat must be -90..90")
        return v

    @field_validator("lng")
    @classmethod
    def _lng_ok(cls, v: float) -> float:
        if not (-180 <= v <= 180):
            raise ValueError("lng must be -180..180")
        return v


class NeedCategory(str, Enum):
    food = "food"
    water = "water"
    shelter = "shelter"
    medical = "medical"


class Need(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    category: NeedCategory
    location: GeoPoint
    severity: int = Field(ge=1, le=5)
    notes: str = ""
    # optional, can be updated by other services
    population_density: int = 0
    available_aid: int = 0


# -----------------------------------------------------------------------------
# In-memory storage (replace with DB in prod)
# -----------------------------------------------------------------------------
NEEDS: List[Need] = [
    Need(
        title="Flooded village needs clean water",
        category=NeedCategory.water,
        location=GeoPoint(lat=31.15, lng=74.20),
        severity=5,
        notes="Urgent request near Lahore",
        population_density=800,
        available_aid=20,
    )
]

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers."""
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# -----------------------------------------------------------------------------
# Health
# -----------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"ok": True}


# -----------------------------------------------------------------------------
# Needs CRUD
# -----------------------------------------------------------------------------
@app.get("/needs", response_model=List[Need])
def list_needs():
    return NEEDS


@app.post("/needs", response_model=Need)
def create_need(n: Need):
    NEEDS.append(n)
    return n


@app.delete("/needs/{need_id}")
def delete_need(need_id: str):
    global NEEDS
    before = len(NEEDS)
    NEEDS = [n for n in NEEDS if n.id != need_id]
    if len(NEEDS) == before:
        raise HTTPException(status_code=404, detail="Need not found")
    return {"deleted": True}


# -----------------------------------------------------------------------------
# Priorities (simple rule-based scoring + toy hotspot summary)
# -----------------------------------------------------------------------------
@app.get("/priorities")
def priorities():
    """
    Returns:
      {
        "top_needs": [{id,title,risk,explain,location:{lat,lng}}],
        "hotspots":  [{center:{lat,lng}, count, avg_risk}],
        "explain": "..."
      }
    """
    def risk(n: Need) -> float:
        # simple risk: higher severity & density, lower available aid
        return round((n.population_density + 1) * n.severity / (n.available_aid + 1), 2)

    scored = [
        {
            "id": n.id,
            "title": n.title,
            "risk": risk(n),
            "explain": f"severity={n.severity}, pop_density={n.population_density}, available_aid={n.available_aid}",
            "location": {"lat": n.location.lat, "lng": n.location.lng},
        }
        for n in NEEDS
    ]

    top = sorted(scored, key=lambda x: x["risk"], reverse=True)[:5]

    # very small hotspot summary (grid bucket by ~0.2°)
    buckets = {}
    for n in NEEDS:
        key = (round(n.location.lat / 0.2), round(n.location.lng / 0.2))
        buckets.setdefault(key, []).append(n)

    hots = []
    for key, items in buckets.items():
        if len(items) < 2:
            continue
        avg_lat = sum(i.location.lat for i in items) / len(items)
        avg_lng = sum(i.location.lng for i in items) / len(items)
        avg_risk = round(
            sum((i.population_density + 1) * i.severity / (i.available_aid + 1) for i in items)
            / len(items),
            2,
        )
        hots.append({"center": {"lat": avg_lat, "lng": avg_lng}, "count": len(items), "avg_risk": avg_risk})

    return {"top_needs": top, "hotspots": hots, "explain": "Higher risk combines density, severity, and low nearby aid."}


# -----------------------------------------------------------------------------
# Overpass /resource-search (accurate, U.S.-biased, no random fallbacks)
# -----------------------------------------------------------------------------
@app.get("/resource-search")
async def resource_search(
    lat: float,
    lng: float,
    mode: Literal["need", "donate"] = "need",
    categories: Optional[List[str]] = Query(default=None),
    radius_m: int = 15_000,  # tighter default for accuracy
    limit: int = 60,
    debug: int = 0,          # set ?debug=1 to receive diagnostic info
):
    """
    Lookup nearby resources using the Overpass (OpenStreetMap) API.
    Returns list of dicts: {name, category, location:{lat,lng}, url, distance_km}
    - mode="need"     → food/water/shelter/medical
    - mode="donate"   → donation drop-offs (charity shops, food banks, etc.)
    Notes:
      * No synthetic fallback points.
      * Progressive radius (r, 2r, 4r) if initial search is empty.
      * Sorted by distance and trimmed to `limit`.
    """

    # ---- Validate inputs -----------------------------------------------------
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        return JSONResponse({"detail": "Invalid lat/lng"}, status_code=400)

    radius_m = int(max(2_000, min(80_000, radius_m)))
    limit = int(max(1, min(200, limit)))

    # normalize categories
    cats = [c.lower().strip() for c in (categories or []) if c and c.strip()]
    if not cats:
        cats = ["food", "water", "shelter", "medical"] if mode == "need" else [
            "food", "clothes", "furniture", "books", "electronics", "water", "medical_supplies", "shelter_supplies"
        ]

    # ---- U.S.-leaning tag maps (broader coverage) ---------------------------
    NEED_MAP = {
        "food": [
            'node["amenity"="food_bank"]',
            'node["social_facility"="food_bank"]',
            'node["amenity"="soup_kitchen"]',
            'node["social_facility"="soup_kitchen"]',
            'node["amenity"="community_kitchen"]',
        ],
        "water": [
            'node["amenity"="drinking_water"]',
            'node["emergency"="water_point"]',
            'node["amenity"="water_tap"]',
        ],
        "shelter": [
            'node["amenity"="social_facility"]["social_facility"="shelter"]',
            'node["social_facility"="shelter"]',
            'node["amenity"="shelter"]',
        ],
        "medical": [
            'node["amenity"="hospital"]',
            'node["amenity"="clinic"]',
            'node["amenity"="doctors"]',
            'node["amenity"="pharmacy"]',
            'node["healthcare"]',
        ],
    }
    DONATE_MAP = {
        "food": ['node["amenity"="food_bank"]'],
        "clothes": ['node["amenity"="clothes_bank"]', 'node["shop"="charity"]'],
        "furniture": ['node["shop"="charity"]', 'node["amenity"="recycling"]'],
        "books": ['node["shop"="charity"]', 'node["amenity"="library"]'],
        "electronics": ['node["shop"="charity"]', 'node["amenity"="recycling"]'],
        "water": ['node["amenity"="drinking_water"]'],
        "medical_supplies": ['node["amenity"="pharmacy"]'],
        "shelter_supplies": ['node["shop"="charity"]'],
    }
    TAG_MAP = NEED_MAP if mode == "need" else DONATE_MAP

    def build_query(r_m: int) -> str:
        around = f"(around:{r_m},{lat},{lng})"
        blocks = []
        for c in cats:
            for selector in TAG_MAP.get(c, []):
                blocks.append(f"{selector}{around};")
        if not blocks:
            return ""
        return f"""
[out:json][timeout:25];
(
  {' '.join(blocks)}
);
out center {min(200, limit)};
""".strip()

    async def run_overpass(r_m: int) -> List[dict]:
        q = build_query(r_m)
        if not q:
            return []
        url = "https://overpass-api.de/api/interpreter"
        async with httpx.AsyncClient(timeout=25) as client:
            resp = await client.post(url, data={"data": q})
        if resp.status_code != 200:
            raise RuntimeError(f"Overpass HTTP {resp.status_code}")
        return resp.json().get("elements", [])

    # ---- progressive radius: r, 2r, 4r (capped) -----------------------------
    tried = []
    elements: List[dict] = []
    for r in (radius_m, min(2 * radius_m, 40_000), min(4 * radius_m, 80_000)):
        try:
            el = await run_overpass(r)
            tried.append((r, len(el)))
            elements = el
            if elements:
                break
        except Exception as e:
            tried.append((r, f"error:{e}"))

    if not elements:
        return [] if not debug else {"results": [], "debug": {"tried": tried, "cats": cats, "mode": mode}}

    # ---- normalize & distance filter ----------------------------------------
    out: List[dict] = []
    for el in elements:
        # prefer 'center' (for ways/relations), else node lat/lon
        if "center" in el:
            lat2 = el["center"].get("lat")
            lng2 = el["center"].get("lon")
        else:
            lat2 = el.get("lat")
            lng2 = el.get("lon")
        if not (isinstance(lat2, (float, int)) and isinstance(lng2, (float, int))):
            continue

        dist_km = _haversine_km(lat, lng, float(lat2), float(lng2))
        # Cap at 4x initial radius (in case we expanded)
        if dist_km * 1000 > 4 * radius_m:
            continue

        tags = el.get("tags", {}) or {}
        name = tags.get("name") or tags.get("operator") or "Resource"

        # infer category label from tags if possible; else first requested
        if mode == "donate":
            label = "donation_dropoff"
        else:
            label = None
            if tags.get("amenity") in {"drinking_water", "water_tap"} or tags.get("emergency") == "water_point":
                label = "water"
            elif tags.get("amenity") in {"food_bank", "soup_kitchen", "community_kitchen"} or \
                 tags.get("social_facility") in {"food_bank", "soup_kitchen"}:
                label = "food"
            elif tags.get("amenity") == "shelter" or tags.get("social_facility") == "shelter":
                label = "shelter"
            elif tags.get("amenity") in {"hospital", "clinic", "doctors", "pharmacy"} or "healthcare" in tags:
                label = "medical"
            if not label:
                label = (cats[0] if cats else "resource")

        out.append({
            "name": name,
            "category": label,
            "location": {"lat": float(lat2), "lng": float(lng2)},
            "url": f"https://www.google.com/maps?q={lat2},{lng2}",
            "distance_km": round(dist_km, 2),
        })

    # sort & trim
    out.sort(key=lambda r: r["distance_km"])
    out = out[:limit]

    return out if not debug else {"results": out, "debug": {"tried": tried, "cats": cats, "mode": mode}}
