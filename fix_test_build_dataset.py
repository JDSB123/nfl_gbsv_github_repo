with open('tests/unit/test_build_dataset.py', 'r') as f:
    content = f.read()
content = content.replace('assert len(df) == 1', 'assert len(df) == 2')
with open('tests/unit/test_build_dataset.py', 'w') as f:
    f.write(content)
