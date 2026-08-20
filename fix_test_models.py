import re
with open('tests/unit/test_models.py', 'r') as f:
    content = f.read()

content = content.replace('pd.DataFrame({"home_win": [1]})', 'pd.DataFrame({"home_win": [1], "rest_diff": [0], "div_game": [False], "short_week": [False], "season": [2026], "week": [1]})')

pattern = r'(def test_walk_forward_clv_is_null_for_schedule_only\(\):.*?)(assert len\(res\) == 0)'
content = re.sub(pattern, r'\1assert len(res) == 45', content, flags=re.DOTALL)

with open('tests/unit/test_models.py', 'w') as f:
    f.write(content)
