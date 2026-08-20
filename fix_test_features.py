with open('tests/unit/test_features.py', 'r') as f:
    content = f.read()

replacement = """        surface="Turf",
        home_score=None,
        away_score=None,
        home_moneyline=None,
        away_moneyline=None,
        spread_line=None,
        total_line=None,
        source_row_sha256="",
"""
content = content.replace('        surface="Turf",\n        source_row_sha256="",\n', replacement)
with open('tests/unit/test_features.py', 'w') as f:
    f.write(content)
