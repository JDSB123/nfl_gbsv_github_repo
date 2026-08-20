with open('src/gbsv_nfl/models/baseline.py', 'r') as f:
    content = f.read()

content = content.replace("""                if record.home_score is None or record.away_score is None:
                    continue""", "")

labels_original = """                # Label formulation
                home_win = int(record.home_score > record.away_score)

                # Cover
                if record.spread_line is not None:
                    home_cover = int(record.home_score + record.spread_line > record.away_score)
                else:
                    home_cover = None

                # Over
                if record.total_line is not None:
                    over = int(record.home_score + record.away_score > record.total_line)
                else:
                    over = None"""

labels_new = """                # Label formulation
                if record.home_score is not None and record.away_score is not None:
                    home_win = int(record.home_score > record.away_score)
                    if record.spread_line is not None:
                        home_cover = int(record.home_score + record.spread_line > record.away_score)
                    else:
                        home_cover = None
                    if record.total_line is not None:
                        over = int(record.home_score + record.away_score > record.total_line)
                    else:
                        over = None
                else:
                    home_win = None
                    home_cover = None
                    over = None"""

content = content.replace(labels_original, labels_new)

with open('src/gbsv_nfl/models/baseline.py', 'w') as f:
    f.write(content)
