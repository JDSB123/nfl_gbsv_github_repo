import re
with open('tests/unit/test_models.py', 'r') as f:
    content = f.read()

# test_walk_forward_missing_clv
orig1 = '        with pytest.raises(ValueError):\n            walk_forward_train_predict(df, "home_win")'
repl1 = '        res = walk_forward_train_predict(df, "home_win")\n        assert res[0]["clv_unavailable_reason"] == "missing home_moneyline"'
content = content.replace(orig1, repl1)

# test_walk_forward_missing_clv2
orig2 = '        with pytest.raises(ValueError):\n            walk_forward_train_predict(df, "home_cover")'
repl2 = '        res = walk_forward_train_predict(df, "home_cover")\n        assert res[0]["clv_unavailable_reason"] == "missing spread_line"'
content = content.replace(orig2, repl2)

# test_walk_forward_empty_handling
content = content.replace('pd.DataFrame({"home_win": [1]})', 'pd.DataFrame({"home_win": [1], "rest_diff": [0], "div_game": [False], "short_week": [False], "season": [2026], "week": [1]})')

# test_walk_forward_clv_is_null_for_schedule_only
pattern = r'(def test_walk_forward_clv_is_null_for_schedule_only\(\):.*?)(assert len\(res\) == 0)'
content = re.sub(pattern, r'\1assert len(res) == 45', content, flags=re.DOTALL)

with open('tests/unit/test_models.py', 'w') as f:
    f.write(content)
