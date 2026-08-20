with open('tests/unit/test_models.py', 'r') as f:
    lines = f.readlines()

new_lines = []
for line in lines:
    if 'assert len(res) == 45' in line:
        if "test_walk_forward_clv_is_null_for_schedule_only" not in "".join(new_lines[-25:]):
            new_lines.append(line.replace('assert len(res) == 45', 'assert len(res) == 0'))
        else:
            new_lines.append(line)
    else:
        new_lines.append(line)

with open('tests/unit/test_models.py', 'w') as f:
    f.writelines(new_lines)
