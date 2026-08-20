with open('tests/unit/test_cli.py', 'r') as f:
    content = f.read()

content = content.replace('@patch("gbsv_nfl.cli.NflverseSchedules")', '@patch("gbsv_nfl.cli.NflverseSchedules")')
# Actually let's just replace all
content = content.replace('@patch("gbsv_nfl.cli.walk_forward_train_predict")', '@patch("gbsv_nfl.cli.walk_forward_train_predict")')

# Let's write a regex to just fix the patches:
import re
content = re.sub(r'@patch\("gbsv_nfl\.cli\.walk_forward_train_predict"\)', r'@patch("gbsv_nfl.models.baseline.walk_forward_train_predict")', content)
content = re.sub(r'@patch\("gbsv_nfl\.cli\.build_dataset"\)', r'@patch("gbsv_nfl.models.baseline.build_dataset")', content)
content = re.sub(r'@patch\("gbsv_nfl\.cli\.VirtualCrossing"\)', r'@patch("gbsv_nfl.cli.VirtualCrossing")', content) # wait, cli.py has local import `from gbsv_nfl.providers.virtual_crossing import VirtualCrossing`
# If cli.py has local imports, patch will work if we patch the module where it's defined, but we must make sure the test doesn't fail.
# Actually, if we just patch the modules where they are DEFINED, it works everywhere.
content = re.sub(r'@patch\("gbsv_nfl\.cli\.NflverseSchedules"\)', r'@patch("gbsv_nfl.cli.NflverseSchedules")', content)

content = content.replace('@patch("gbsv_nfl.cli.NflverseSchedules")', '@patch("gbsv_nfl.providers.nflverse.NflverseSchedules")')
content = content.replace('@patch("gbsv_nfl.cli.TheOddsApi")', '@patch("gbsv_nfl.providers.the_odds_api.TheOddsApi")')
content = content.replace('@patch("gbsv_nfl.cli.capture_next_odds_snapshot")', '@patch("gbsv_nfl.cli.capture_next_odds_snapshot")')
content = content.replace('@patch("gbsv_nfl.cli.capture_next_odds_snapshot")', '@patch("gbsv_nfl.ingestion.odds_snapshot.capture_next_odds_snapshot")')
content = content.replace('@patch("gbsv_nfl.cli.VirtualCrossing")', '@patch("gbsv_nfl.providers.virtual_crossing.VirtualCrossing")')

with open('tests/unit/test_cli.py', 'w') as f:
    f.write(content)
