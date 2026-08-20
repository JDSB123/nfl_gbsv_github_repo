import re
with open('tests/unit/test_models.py', 'r') as f:
    content = f.read()

content = re.sub(
    r'with pytest\.raises\(ValueError\):\s+walk_forward_train_predict\(df, "home_win"\)',
    'res = walk_forward_train_predict(df, "home_win")\n        assert res[0]["clv_unavailable_reason"] == "missing home_moneyline"',
    content
)
content = re.sub(
    r'with pytest\.raises\(ValueError\):\s+walk_forward_train_predict\(df, "home_cover"\)',
    'res = walk_forward_train_predict(df, "home_cover")\n        assert res[0]["clv_unavailable_reason"] == "missing spread_line"',
    content
)

with open('tests/unit/test_models.py', 'w') as f:
    f.write(content)
