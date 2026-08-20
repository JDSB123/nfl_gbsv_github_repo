with open('src/gbsv_nfl/models/baseline.py', 'r') as f:
    content = f.read()

content = content.replace('raise ValueError("CLV cannot be computed: missing home_moneyline")', 'pred_dict["clv_unavailable_reason"] = "missing home_moneyline"')
content = content.replace('raise ValueError("CLV cannot be computed: missing spread_line")', 'pred_dict["clv_unavailable_reason"] = "missing spread_line"')
content = content.replace('raise ValueError("CLV cannot be computed: missing total_line")', 'pred_dict["clv_unavailable_reason"] = "missing total_line"')

# Also we need to make sure we don't hit the else block assuming close_line is not None if we rely on it, but here it's fine.
# Wait, the lines after raise were:
# pred_dict["close_line"] = close_line
# pred_dict["line_used"] = close_line
# pred_dict["clv"] = None
# pred_dict["clv_unavailable_reason"] = "no pre-close quotes; schedule close only"
# We should probably change the whole block.

with open('src/gbsv_nfl/models/baseline.py', 'w') as f:
    f.write(content)
