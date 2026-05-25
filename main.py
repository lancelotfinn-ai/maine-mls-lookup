"""
Maine MLS Lookup Service
------------------------
FastAPI service exposing the Tool 2 lookup function.
Loads closed_df and current_df from Parquet files at startup,
then filters them on demand via the /lookup endpoint.

Environment variables (set in Railway dashboard):
  PARQUET_CLOSED   - URL or path to closed_df_for_lookup.parquet
  PARQUET_CURRENT  - URL or path to current_df_for_lookup.parquet
  API_KEY          - simple bearer token to protect the endpoint
                     (set to any random string; pass in Authorization header)
"""

import os
import math
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

# ============================================================
# STARTUP: LOAD DATA
# ============================================================
app = FastAPI(title="Maine MLS Lookup", version="1.0")

# Allow the chat frontend (any origin during development;
# lock this down to your actual domain in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

CLOSED_DF: pd.DataFrame = None
CURRENT_DF: pd.DataFrame = None

@app.on_event("startup")
async def load_data():
    global CLOSED_DF, CURRENT_DF

    closed_path  = os.environ.get("PARQUET_CLOSED",  "data/closed_df_for_lookup.parquet")
    current_path = os.environ.get("PARQUET_CURRENT", "data/current_df_for_lookup.parquet")

    print(f"Loading closed sales from:   {closed_path}")
    CLOSED_DF  = pd.read_parquet(closed_path)
    print(f"  Rows: {len(CLOSED_DF)}")

    print(f"Loading current listings from: {current_path}")
    CURRENT_DF = pd.read_parquet(current_path)
    print(f"  Rows: {len(CURRENT_DF)}")

    # Ensure numeric price columns exist
    if "price_num" not in CLOSED_DF.columns:
        CLOSED_DF["price_num"] = (
            CLOSED_DF["Closed.Price"]
            .astype(str)
            .str.replace(r"[^0-9.]", "", regex=True)
            .replace("", float("nan"))
            .astype(float)
        )

    if "List.Price_num" not in CURRENT_DF.columns:
        CURRENT_DF["List.Price_num"] = (
            CURRENT_DF["List.Price"]
            .astype(str)
            .str.replace(r"[^0-9.]", "", regex=True)
            .replace("", float("nan"))
            .astype(float)
        )

    # Ensure SqFt is numeric
    for df in [CLOSED_DF, CURRENT_DF]:
        df["SqFt.Finished.Total"] = pd.to_numeric(
            df["SqFt.Finished.Total"], errors="coerce"
        )

    print("Data loaded successfully.")


# ============================================================
# AUTH
# ============================================================
security = HTTPBearer(auto_error=False)

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    api_key = os.environ.get("API_KEY", "")
    if not api_key:
        return  # no key configured -- open access (dev mode)
    if credentials is None or credentials.credentials != api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# ============================================================
# REQUEST MODEL
# All fields are optional -- omit to leave unconstrained
# ============================================================
class LookupRequest(BaseModel):
    # Geography
    county:        Optional[list[str]] = None   # e.g. ["Kennebec", "Somerset"]
    town:          Optional[list[str]] = None   # e.g. ["Gardiner", "Randolph"]

    # Property type
    prop_subtype:  Optional[list[str]] = None   # "SF", "CN", "MH"

    # Size
    beds_min:      Optional[int]   = None
    beds_max:      Optional[int]   = None
    baths_min:     Optional[float] = None
    sqft_min:      Optional[float] = None
    sqft_max:      Optional[float] = None
    acres_min:     Optional[float] = None
    acres_max:     Optional[float] = None
    year_built_min:Optional[int]   = None
    year_built_max:Optional[int]   = None

    # Price (closed price for closed_df; list price for current_df)
    price_min:     Optional[float] = None
    price_max:     Optional[float] = None

    # Water (1 = must have)
    waterfront:    Optional[int] = None
    water_view:    Optional[int] = None
    rec_water:     Optional[int] = None

    # Heating
    heat_type:     Optional[list[str]] = None
    # valid values: "heatpump", "baseboard", "hotwater",
    #               "forcedair", "woodstove", "pelletstove", "radiant"

    # Cooling (1 = must have any cooling)
    cooling:       Optional[int] = None

    # Garage (1 = Garage == "Y")
    garage:        Optional[int] = None

    # Amenities (1 = must have)
    barn:          Optional[int] = None
    inlaw_apt:     Optional[int] = None
    pool:          Optional[int] = None
    solar:         Optional[int] = None
    generator:     Optional[int] = None

    # Remarks-derived
    rem_condition_min: Optional[int] = None   # 1-5
    new_roof:          Optional[int] = None
    new_heating:       Optional[int] = None
    new_windows:       Optional[int] = None
    bucolic_min:       Optional[int] = None   # 1-3

    # Property type dummies
    is_condo:      Optional[int] = None
    is_mh:         Optional[int] = None


# ============================================================
# FILTER FUNCTION
# ============================================================
HEAT_MAP = {
    "heatpump":    "feat_heat_heatpump",
    "baseboard":   "feat_heat_baseboard",
    "hotwater":    "feat_heat_hotwater",
    "forcedair":   "feat_heat_forcedair",
    "woodstove":   "feat_heat_woodstove",
    "pelletstove": "feat_heat_pelletstove",
    "radiant":     "feat_heat_radiant",
}

def apply_filters(df: pd.DataFrame, c: LookupRequest, price_col: str) -> pd.DataFrame:
    m = pd.Series([True] * len(df), index=df.index)

    # Geography
    if c.county:
        m &= df["County"].isin(c.county)
    if c.town:
        m &= df["Town"].isin(c.town)

    # Property type
    if c.prop_subtype:
        m &= df["Property.Sub.Type"].isin(c.prop_subtype)

    # Bedrooms
    if c.beds_min is not None:
        m &= pd.to_numeric(df["X..Bedrooms"], errors="coerce") >= c.beds_min
    if c.beds_max is not None:
        m &= pd.to_numeric(df["X..Bedrooms"], errors="coerce") <= c.beds_max

    # Baths
    if c.baths_min is not None:
        m &= pd.to_numeric(df["Total.Baths"], errors="coerce") >= c.baths_min

    # Sqft
    if c.sqft_min is not None:
        m &= df["SqFt.Finished.Total"] >= c.sqft_min
    if c.sqft_max is not None:
        m &= df["SqFt.Finished.Total"] <= c.sqft_max

    # Acres
    if c.acres_min is not None:
        m &= pd.to_numeric(df["Lot.Size.Acres...."], errors="coerce") >= c.acres_min
    if c.acres_max is not None:
        m &= pd.to_numeric(df["Lot.Size.Acres...."], errors="coerce") <= c.acres_max

    # Year built
    if c.year_built_min is not None:
        m &= pd.to_numeric(df["Year.Built"], errors="coerce") >= c.year_built_min
    if c.year_built_max is not None:
        m &= pd.to_numeric(df["Year.Built"], errors="coerce") <= c.year_built_max

    # Price
    if c.price_min is not None:
        m &= df[price_col].notna() & (df[price_col] >= c.price_min)
    if c.price_max is not None:
        m &= df[price_col].notna() & (df[price_col] <= c.price_max)

    # Water
    if c.waterfront == 1:
        m &= df.get("feat_water_frontage", 0) == 1
    if c.water_view == 1:
        m &= (df.get("feat_water_view", 0) == 1) | (df.get("feat_water_view_seasonal", 0) == 1)
    if c.rec_water == 1:
        m &= (
            (df.get("feat_recwater_deeded",    0) == 1) |
            (df.get("feat_recwater_row",        0) == 1) |
            (df.get("feat_recwater_nearby",     0) == 1) |
            (df.get("feat_recwater_oceanfront", 0) == 1) |
            (df.get("feat_recwater_dock",       0) == 1)
        )

    # Heating
    if c.heat_type:
        cols = [HEAT_MAP[h] for h in c.heat_type if h in HEAT_MAP and HEAT_MAP[h] in df.columns]
        if cols:
            m &= df[cols].eq(1).any(axis=1)

    # Cooling
    if c.cooling == 1:
        m &= (
            (df.get("feat_cooling_heatpump", 0) == 1) |
            (df.get("feat_cooling_central",  0) == 1) |
            (df.get("feat_cooling_window",   0) == 1)
        )

    # Garage (uses the Garage Y/N column, not the sparse feat_ columns)
    if c.garage == 1:
        m &= df["Garage"] == "Y"

    # Amenities
    if c.barn      == 1: m &= df.get("feat_barn",          0) == 1
    if c.inlaw_apt == 1: m &= df.get("feat_inlaw_apt",      0) == 1
    if c.pool      == 1: m &= df.get("feat_pool_inground",  0) == 1
    if c.solar     == 1: m &= df.get("feat_solar",          0) == 1
    if c.generator == 1: m &= df.get("feat_generator",      0) == 1

    # Remarks-derived
    if c.rem_condition_min is not None:
        m &= pd.to_numeric(df.get("rem_condition", float("nan")), errors="coerce") >= c.rem_condition_min
    if c.new_roof    == 1: m &= df.get("rem_new_roof",    0) == 1
    if c.new_heating == 1: m &= df.get("rem_new_heating", 0) == 1
    if c.new_windows == 1: m &= df.get("rem_new_windows", 0) == 1
    if c.bucolic_min is not None:
        m &= pd.to_numeric(df.get("rem_bucolic", float("nan")), errors="coerce") >= c.bucolic_min

    # Property type dummies
    if c.is_condo == 1: m &= df.get("is_condo", 0) == 1
    if c.is_mh    == 1: m &= df.get("is_mh",    0) == 1

    return df[m]


# ============================================================
# SUMMARY HELPER
# ============================================================
def summarize(df: pd.DataFrame, price_col: str) -> dict:
    prices = pd.to_numeric(df[price_col], errors="coerce").dropna()
    prices = prices[prices > 0]
    if len(prices) == 0:
        return {"n": len(df), "avg": None, "median": None, "p25": None, "p75": None}
    return {
        "n":      int(len(df)),
        "avg":    round(float(prices.mean())),
        "median": round(float(prices.median())),
        "p25":    round(float(prices.quantile(0.25))),
        "p75":    round(float(prices.quantile(0.75))),
    }


# ============================================================
# ENDPOINTS
# ============================================================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "closed_rows":  len(CLOSED_DF)  if CLOSED_DF  is not None else 0,
        "current_rows": len(CURRENT_DF) if CURRENT_DF is not None else 0,
    }


@app.post("/lookup")
def lookup(request: LookupRequest, _=Depends(verify_token)):
    if CLOSED_DF is None or CURRENT_DF is None:
        raise HTTPException(status_code=503, detail="Data not loaded")

    closed_filtered  = apply_filters(CLOSED_DF,  request, "price_num")
    current_filtered = apply_filters(CURRENT_DF, request, "List.Price_num")

    return {
        "closed":  summarize(closed_filtered,  "price_num"),
        "current": summarize(current_filtered, "List.Price_num"),
    }


# ============================================================
# LOCAL DEV ENTRY POINT
# Run with: python main.py
# ============================================================
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
