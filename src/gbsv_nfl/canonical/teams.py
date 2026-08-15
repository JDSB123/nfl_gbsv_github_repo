"""Canonical identities for the 32 current NFL franchises."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NflTeam:
    team_id: str
    abbreviation: str
    full_name: str
    aliases: tuple[str, ...] = ()


NFL_TEAMS: tuple[NflTeam, ...] = (
    NflTeam("ARI", "ARI", "Arizona Cardinals", ("Cardinals",)),
    NflTeam("ATL", "ATL", "Atlanta Falcons", ("Falcons",)),
    NflTeam("BAL", "BAL", "Baltimore Ravens", ("Ravens",)),
    NflTeam("BUF", "BUF", "Buffalo Bills", ("Bills",)),
    NflTeam("CAR", "CAR", "Carolina Panthers", ("Panthers",)),
    NflTeam("CHI", "CHI", "Chicago Bears", ("Bears",)),
    NflTeam("CIN", "CIN", "Cincinnati Bengals", ("Bengals",)),
    NflTeam("CLE", "CLE", "Cleveland Browns", ("Browns",)),
    NflTeam("DAL", "DAL", "Dallas Cowboys", ("Cowboys",)),
    NflTeam("DEN", "DEN", "Denver Broncos", ("Broncos",)),
    NflTeam("DET", "DET", "Detroit Lions", ("Lions",)),
    NflTeam("GB", "GB", "Green Bay Packers", ("Packers", "GNB")),
    NflTeam("HOU", "HOU", "Houston Texans", ("Texans",)),
    NflTeam("IND", "IND", "Indianapolis Colts", ("Colts",)),
    NflTeam("JAX", "JAX", "Jacksonville Jaguars", ("Jaguars", "JAC")),
    NflTeam("KC", "KC", "Kansas City Chiefs", ("Chiefs", "KAN")),
    NflTeam(
        "LV", "LV", "Las Vegas Raiders", ("Raiders", "LVR", "OAK", "Oakland Raiders")
    ),
    NflTeam(
        "LAC", "LAC", "Los Angeles Chargers", ("Chargers", "SD", "San Diego Chargers")
    ),
    NflTeam("LAR", "LAR", "Los Angeles Rams", ("Rams", "LA", "STL", "St. Louis Rams")),
    NflTeam("MIA", "MIA", "Miami Dolphins", ("Dolphins",)),
    NflTeam("MIN", "MIN", "Minnesota Vikings", ("Vikings",)),
    NflTeam("NE", "NE", "New England Patriots", ("Patriots", "NWE")),
    NflTeam("NO", "NO", "New Orleans Saints", ("Saints", "NOR")),
    NflTeam("NYG", "NYG", "New York Giants", ("Giants",)),
    NflTeam("NYJ", "NYJ", "New York Jets", ("Jets",)),
    NflTeam("PHI", "PHI", "Philadelphia Eagles", ("Eagles",)),
    NflTeam("PIT", "PIT", "Pittsburgh Steelers", ("Steelers",)),
    NflTeam("SEA", "SEA", "Seattle Seahawks", ("Seahawks",)),
    NflTeam("SF", "SF", "San Francisco 49ers", ("49ers", "SFO")),
    NflTeam("TB", "TB", "Tampa Bay Buccaneers", ("Buccaneers", "TAM")),
    NflTeam("TEN", "TEN", "Tennessee Titans", ("Titans", "Houston Oilers")),
    NflTeam(
        "WAS",
        "WAS",
        "Washington Commanders",
        ("Commanders", "Washington Football Team", "Washington Redskins"),
    ),
)


def _normalize_alias(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


TEAM_BY_ALIAS: dict[str, NflTeam] = {}
for _team in NFL_TEAMS:
    for _alias in (_team.team_id, _team.abbreviation, _team.full_name, *_team.aliases):
        _key = _normalize_alias(_alias)
        if _key in TEAM_BY_ALIAS and TEAM_BY_ALIAS[_key] != _team:
            raise RuntimeError(f"ambiguous NFL team alias: {_alias}")
        TEAM_BY_ALIAS[_key] = _team


def resolve_team(value: str) -> NflTeam:
    """Resolve an exact normalized alias; unknown names are never guessed."""
    try:
        return TEAM_BY_ALIAS[_normalize_alias(value)]
    except KeyError as error:
        raise ValueError(f"unknown NFL team alias: {value!r}") from error
