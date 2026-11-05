# NFL Dashboard Contract Analysis

> **2026-11-05 board public projection:** scores/margin/total/model_spread are one coherent projection (`board_projection`); display/fire use Normal cover/over probs; Platt values live under `platt_diagnostics` (alias `calibrated`). Dashboard fields `predicted_*` / `home_cover_prob` / `calibrated` remain. See `docs/data_contracts/MODEL_OUTPUTS.md`.

## Executive Summary

The dashboard's `gbsv-orchestrator` and weekly lineup views expect a specific JSON schema per sport. MLB is the working reference. This document identifies every mismatch between the current NFL output and dashboard expectations.

## Reference Contract (MLB)

Based on `mlb-predictions-latest-sample.json` and `ModelTrigger/football-fetch.js`:

```json
{
  "status": "ok",
  "sport": "MLB",
  "date": "2026-05-13",
  "total_picks": 1,
  "model_tag": "consensus",
  "model_version": "run-sample",
  "checksum": "abc123",
  "slate_version": 2,
  "generated_at": "2026-05-13T12:00:00+00:00",
  "picks": [
    {
      "pick_contract_version": 1,
      "date": "2026-05-13",
      "game_date": "2026-05-13",
      "home_team": "SDP",
      "away_team": "LAD",
      "segment": "FG",
      "market_type": "spread",
      "pick": "LAD +1.5",
      "odds": "-110",
      "risk": 0,
      "to_win": 0,
      "win": 0,
      "is_recommended": true
    }
  ],
  "warning": ""
}
```

## Dashboard Facade Normalization

The `football-fetch.js` module **already normalizes NFL output** to match dashboard expectations. Key transformations:

### For NFL (`normalizeNflPicks`):
- Maps `away_team_id` → `away_team`
- Maps `home_team_id` → `home_team`
- Generates `pick` text from `side`/`line_used`/`market`
- Maps `market` → `market_type` and `canonical_market`
- Maps `kickoff_utc` → `game_time`
- Maps `slate_date_central` → `date`
- Maps `selected_price` → `odds` and `selected_price`
- Maps `p_market_pick_no_vig` → `implied_prob` and `market_no_vig_prob`
- Maps `p_model_pick` → `model_prob`
- Maps `edge` → `edge_vs_fair`
- Generates `model_projection` as `"{p_model_pick * 100}%"`
- Maps `is_recommended` from `official_bets` membership
- Maps `decision`/`recommendation_status` → `presentation_status`
- Extracts `block_reasons` from arrays
- Preserves `market_books` arrays
- Maps `generated_at_utc` → `generated_at`

### Critical Fields Dashboard Requires (from weekly-lineup-controller.js and unified-picks-fetcher.js):

1. **Top-level**:
   - `sport` (string: "NFL")
   - `status` (string: "published", "blocked", "triggered", etc.)
   - `total_picks` (number)
   - `recommended_count` (number)
   - `picks` (array)
   - `generated_at` (ISO timestamp)
   - `date` (YYYY-MM-DD)

2. **Per pick**:
   - `sport` / `league` (string)
   - `away_team` / `home_team` (abbrev strings)
   - `away_team_name` / `home_team_name` (full names)
   - `game_time` (ISO timestamp)
   - `date` (YYYY-MM-DD)
   - `segment` (normalized: "FG", "1H", "1Q")
   - `market_type` / `canonical_market` (string)
   - `pick` / `selection` (readable text: "LAD +1.5")
   - `selection_team` (abbrev)
   - `selection_type` ("Over", "Under", or "")
   - `line` (numeric or null)
   - `odds` / `selected_price` (American odds)
   - `implied_prob` / `market_no_vig_prob` (0-1 probability)
   - `model_prob` (0-1 probability)
   - `edge_vs_fair` (signed edge)
   - `model_projection` (formatted string: "52.3%")
   - `is_recommended` (boolean)
   - `recommended_pick` (string when recommended)
   - `block_reasons` (array of strings)
   - `decision` / `recommendation_status` (PASS, LEAN, DATA_QUALITY_BLOCK, etc.)
   - `presentation_status` ("recommended", "research", etc.)
   - `market_books` (array of sportsbook strings)

## Current NFL Output Structure

From `function_app.py` → `api/nfl/fetch` → `build_today_pick_card`:

### Top-level fields:
```python
{
    "schema_version": "nfl-pick-card-v2",
    "generated_at_utc": "...",
    "date": "...",  # central slate date
    "run_id": "pipeline-2026-10-09",
    "model_version": "...",
    "season": 2026,
    "lookahead_hours": 168,
    "staking_policy": "PASS",
    "official_bet_count": 0,
    "official_bets": [],
    "tracking_lean_count": N,
    "tracking_leans": [...],
    "pick_count": 10,
    "picks": [...],  # top 10 leans
    "games": [...]  # full game diagnostic rows
}
```

### Per pick (from `_score_row` in picks.py):
```python
{
    "game_id": "2026_01_LAC_KC",
    "week": 1,
    "kickoff_utc": "...",
    "kickoff_central": "...",
    "slate_date_central": "...",
    "away_team_id": "LAC",
    "home_team_id": "KC",
    "segment": "FG",
    "market": "spread",
    "target": "home_cover",
    "generated_at_utc": "...",
    "decision": "LEAN" | "PASS" | "DATA_QUALITY_BLOCK",
    "reason": "...",
    "pick_team_id": "KC",  # or null for totals
    "side": "home" | "away" | "over" | "under",
    "p_model_pick": 0.534,
    "p_model_home": 0.534,  # or null
    "p_model_over": null,  # or numeric
    "p_market_pick_no_vig": 0.5,
    "p_market_home_no_vig": 0.5,  # or null
    "p_market_away_no_vig": 0.5,  # or null
    "p_market_over_no_vig": null,
    "p_market_under_no_vig": null,
    "edge": 0.034,
    "selected_price": -110,
    "selected_price_source": "median_consensus_book_price_at_line_used",
    "home_moneyline": -150,
    "away_moneyline": +130,
    "model_quality": "candidate_v4_forward_clv_gate",
    "model_feature_family": "v5_injury_weather_market",
    "model_feature_count": 42,
    "market_probability_method": "no_vig_two_way",
    "market_book_count": 5,
    "market_books": ["draftkings", "fanduel", "..."],
    "market_quote_asof_utc": "...",
    "line_used": -3.5,
    "line_convention": "home_handicap",
    "close_line": null,
    "clv": null,
    "staking_policy": "PASS"
}
```

## Mismatches Identified

### 1. **No readable `pick` text in board output**
- **Issue**: The NFL pick rows expose `side`, `pick_team_id`, `line_used`, and `market`, but do NOT generate a human-readable "KC -3.5" or "Over 47.5" string.
- **Impact**: Dashboard cannot display picks without client-side assembly.
- **Fix**: Generate `pick` field in pick rows (similar to NCAAF's `replaceTeamPrefix`).

### 2. **`p_model_pick` / `p_market_pick_no_vig` / `edge` are NULL in predictions/latest.json board**
- **Issue**: The `predictions/latest.json` static board (from `public_board_view`) shows `p_model=null`, `edge=null` even though the pick-card has these values.
- **Impact**: Dashboard reads may show empty model probabilities.
- **Fix**: Ensure board serialization includes model probabilities and edge when available.

### 3. **Team naming inconsistency**
- **NFL**: Uses `away_team_id` / `home_team_id` (abbrev only, e.g. "KC")
- **Dashboard**: Expects `away_team` / `home_team` (abbrev) AND `away_team_name` / `home_team_name` (full name)
- **Status**: `football-fetch.js` **already handles this** via `nflTeamName(abbr)` + `resolveClub`.
- **No fix needed in NFL producer**.

### 4. **Segment naming**
- **NFL**: "FG", "1H", "1Q" (correct)
- **Dashboard**: Normalizes to same via `normalizeSegment`
- **Status**: ✅ Compatible

### 5. **Market field names**
- **NFL**: `market` (e.g. "spread")
- **Dashboard**: Expects `market_type` AND `canonical_market`
- **Status**: `football-fetch.js` maps `market` → `market_type` and `canonical_market`
- **No fix needed in NFL producer**.

### 6. **Timestamp field names**
- **NFL**: `kickoff_utc`, `generated_at_utc`
- **Dashboard**: Expects `game_time`, `generated_at`
- **Status**: `football-fetch.js` maps `kickoff_utc` → `game_time`, `generated_at_utc` → `generated_at`
- **No fix needed in NFL producer**.

### 7. **Decision/status vocabulary**
- **NFL**: `decision` = "LEAN" | "PASS" | "DATA_QUALITY_BLOCK"
- **Dashboard**: Expects `is_recommended` boolean + `recommendation_status` + `presentation_status`
- **Status**: `football-fetch.js` derives:
  - `is_recommended` from `official_bets` membership
  - `presentation_status` from `decision` (recommended | research)
  - Preserves `decision` and `recommendation_status`
- **No fix needed in NFL producer**.

### 8. **Block reasons**
- **NFL**: `reason` (single string)
- **Dashboard**: Expects `block_reasons` (array of strings)
- **Status**: `football-fetch.js` wraps `reason` into array when needed
- **Issue**: The pick-card generator does NOT populate a `block_reasons` array field; it only has `reason`.
- **Fix**: Add `block_reasons: [reason]` to blocked rows in `_build_pick_row`.

### 9. **Missing `selection_team` and `selection_type` fields**
- **NFL**: Has `pick_team_id` and `side`
- **Dashboard**: Expects `selection_team` (abbrev) and `selection_type` ("Over", "Under", or "")
- **Status**: `football-fetch.js` maps these
- **No fix needed in NFL producer**.

### 10. **Model projection formatting**
- **NFL**: `p_model_pick` (0.534 numeric)
- **Dashboard**: Expects `model_projection` (formatted string: "53.4%")
- **Status**: `football-fetch.js` generates this
- **No fix needed in NFL producer**.

### 11. **Top-level contract mismatch**
- **Dashboard expects**:
  - `sport: "NFL"`
  - `status: "published" | "blocked" | ...`
  - `contract_version: "gbsv-fetch-v1"`
- **NFL returns**:
  - `schema_version: "nfl-pick-card-v2"`
  - No `sport` field at top level
  - `ready: true/false` instead of `status`
- **Status**: `football-fetch.js` function `footballStatus` wraps NFL output and adds:
  - `contract_version: "gbsv-fetch-v1"`
  - `sport: "nfl"`
  - `status: "published" | "blocked" | ...`
  - `total_picks`, `recommended_count`
- **No fix needed in NFL producer** (facade handles this).

## Recommended Changes to NFL Producer

### Must-Have (blocks clean dashboard rendering):

1. **Add `pick` field to every pick row**
   - Location: `src/gbsv_nfl/evaluation/picks.py` → `_score_row`
   - Generate human-readable pick text:
     - Spread: "KC -3.5", "LAC +3.5"
     - Total: "Over 47.5", "Under 47.5"
     - Moneyline: "KC ML", "LAC ML"
     - Team total: "KC Over 24.5", "LAC Under 17.5"
   - Include in both pick-card picks AND board view

2. **Add `block_reasons` array to blocked rows**
   - Location: `src/gbsv_nfl/evaluation/picks.py` → `_build_pick_row`
   - When `decision == "DATA_QUALITY_BLOCK"`, include `block_reasons: [reason]`

3. **Populate model probabilities in board view**
   - Location: `src/gbsv_nfl/pipeline/board.py` → `public_board_view`
   - Ensure `p_model`, `p_market_no_vig`, `edge` are included when available
   - Currently board strips these (shows null)

### Nice-to-Have (improves dashboard UX):

4. **Add `recommended_pick` field**
   - When `is_recommended=true`, copy `pick` to `recommended_pick`
   - Dashboard shows this in betting slip

5. **Improve `reason` clarity for common blocks**
   - Current: "market baseline unavailable: no quotes for line -3.5"
   - Better: "No sportsbook quotes at line -3.5"

## Dashboard-Side Changes (if any)

**NONE REQUIRED** for basic NFL rendering. The `football-fetch.js` facade already handles:
- Team name resolution
- Field name mapping
- Status normalization
- Pick text generation (from NFL's structured fields)

If NFL adds `pick` field as recommended, the facade can pass it through directly instead of generating it.

## Testing Strategy

1. **Capture real NFL payload** from `api/nfl/fetch`
2. **Run through dashboard normalizer** (`normalizeNflPicks`)
3. **Validate output schema** matches MLB contract
4. **Load into weekly lineup view** and verify:
   - All picks render
   - Model probabilities show
   - Edge displays
   - Blocked picks show reasons
   - Status badges correct (PASS vs recommended)

## Contract Test Requirements

Create `tests/contracts/test_nfl_dashboard_contract.py`:

```python
def test_nfl_pick_has_required_dashboard_fields():
    """Every NFL pick must include fields the dashboard weekly lineup expects."""
    pick = build_sample_pick()
    
    # Identity
    assert "game_id" in pick
    assert "away_team_id" in pick
    assert "home_team_id" in pick
    
    # Timing
    assert "kickoff_utc" in pick
    assert "date" in pick or "slate_date_central" in pick
    
    # Market
    assert "segment" in pick  # FG, 1H, 1Q
    assert "market" in pick  # spread, total, moneyline, etc.
    
    # Selection (facade maps these)
    assert "side" in pick  # home/away/over/under
    assert "pick" in pick  # REQUIRED: human-readable text
    
    # Pricing
    assert "line_used" in pick or pick["market"] == "moneyline"
    assert "selected_price" in pick or pick["decision"] == "DATA_QUALITY_BLOCK"
    
    # Model
    assert "p_model_pick" in pick or pick["decision"] == "DATA_QUALITY_BLOCK"
    assert "p_market_pick_no_vig" in pick or pick["decision"] == "DATA_QUALITY_BLOCK"
    assert "edge" in pick or pick["decision"] == "DATA_QUALITY_BLOCK"
    
    # Status
    assert "decision" in pick
    assert "reason" in pick
    assert "block_reasons" in pick  # REQUIRED: must be array
    
    # Books
    assert "market_books" in pick or pick["decision"] == "DATA_QUALITY_BLOCK"

def test_nfl_pick_card_top_level_structure():
    """Pick card must have dashboard-compatible top-level fields."""
    card = build_today_pick_card(...)
    
    # The facade adds these, but NFL should be compatible
    assert "generated_at_utc" in card
    assert "date" in card
    assert "picks" in card
    assert isinstance(card["picks"], list)
    assert "official_bets" in card or "recommended_count" in card
```

## Summary of Required NFL Code Changes

1. **Add `pick` field generation** in `_score_row` (picks.py)
2. **Add `block_reasons` array** in blocked rows (picks.py)
3. **Preserve model probabilities** in board view (board.py)
4. **Add contract tests** (test_nfl_dashboard_contract.py)

Dashboard facade already handles remaining mappings.
