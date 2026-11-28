# ruff: noqa
# Team-game RZ / 3rd / 4th down counts from nflverse PBP 2015-2026 (cache).
import pandas as pd
C="/workspace/feat1018/cache/"
cols=["game_id","season","week","posteam","defteam","yardline_100","fixed_drive","fixed_drive_result",
      "third_down_converted","third_down_failed","fourth_down_converted","fourth_down_failed","season_type"]
out=[]
for y in range(2015,2027):
    p=pd.read_csv(C+f"pbp_{y}.csv.gz",usecols=lambda c:c in cols,low_memory=False)
    p=p[p.posteam.notna()]
    d=p.groupby(["game_id","posteam","defteam","fixed_drive"]).agg(mny=("yardline_100","min"),res=("fixed_drive_result","last")).reset_index()
    d["trip"]=(d.mny<=20).astype(int); d["rztd"]=((d.mny<=20)&(d.res=="Touchdown")).astype(int)
    rz=d.groupby(["game_id","posteam","defteam"])[["trip","rztd"]].sum()
    dn=p.groupby(["game_id","posteam","defteam"])[["third_down_converted","third_down_failed","fourth_down_converted","fourth_down_failed"]].sum()
    g=rz.join(dn).reset_index(); g["season"]=y; out.append(g); print(y,len(g),flush=True)
pd.concat(out).to_csv("team_game.csv",index=False)
