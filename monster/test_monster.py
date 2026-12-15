"""Monster Battle independent audit. Run: python test_monster.py /path/to/monster
Requires opencv-python and numpy; scikit-image optional for real photo test.
Does not modify the original game's collection files.
"""
import sys, pathlib, tempfile, random, time, itertools
from unittest.mock import patch
if len(sys.argv)>1: sys.path.insert(0,str(pathlib.Path(sys.argv[1]).resolve()))
import cv2, numpy as np
import config
from config import Detection
from modules.p01_object_finder import ObjectFinder
from modules.p02_object_tracker import ObjectTracker
from modules.p03_game_rules import GameRulesEngine
from modules.p04_battle_balance import run_monte_carlo_balance_test, _simulate_single_battle
from modules.p05_monster_artist import MonsterArtist
from modules.p06_evolution import EvolutionDetector
from modules.p07_collection import PokedexCollection
from modules.p08_rare_monsters import RareMonsterClassifier
from modules.p09_test_runner import run_offline_evaluation
from main import create_mock_desk_frame
cv2.setNumThreads(2)
random.seed(42)
passed=failed=skipped=0

def check(name, condition, details=''):
    global passed,failed
    passed+=bool(condition); failed+=not bool(condition)
    print(f"{'PASS' if condition else 'FAIL'} | {name} | {details}")
def det(c,x,y=320): return Detection(c,.9,(x-45,y-60,x+45,y+60))
def tracks(*ds): return ObjectTracker().update(list(ds))
def battle():
    tr=tracks(det('cup',300),det('apple',900)); r=GameRulesEngine(); r.update(tr,now=0); return r,tr

print('=== Built-in metrics ===')
print(run_offline_evaluation()); print(run_monte_carlo_balance_test())
print('=== Independent checks ===')
f=ObjectFinder(); blank=np.zeros((720,1280,3),np.uint8)
check('ONNX model loads',f.backend=='yolo_onnx',f.backend)
t=time.perf_counter(); no=f.detect(blank); elapsed=time.perf_counter()-t
check('Blank image has no detections',not no,f'{elapsed:.3f}s first inference')
try:
    from skimage import data
    rgb=data.coffee(); im=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(1280,720))
except (ImportError,OSError,RuntimeError) as e:
    skipped+=1; print('SKIP | Real cup photo unavailable |',e)
else:
    for name,photo in [('normal',im),('horizontal flip',cv2.flip(im,1)),('dim 35%',(im*.35).astype(np.uint8))]:
        f.smoother.reset(); t=time.perf_counter(); out=f.detect(photo); dur=time.perf_counter()-t
        check('Real cup photo / '+name,any(d.class_name=='cup' for d in out),str([(d.class_name,round(d.confidence,3)) for d in out])+f' {dur:.3f}s')
    # Compare aspect ratio preserving input (not a change to shipped code).
    a=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    lb=cv2.copyMakeBorder(cv2.resize(a,(640,427)),106,107,0,0,cv2.BORDER_CONSTANT,value=(114,114,114)); f.smoother.reset()
    print('INFO | Letterbox experiment |',[(d.class_name,round(d.confidence,3)) for d in f.detect(lb)])
# Tracker
t=ObjectTracker(); initial=t.update([det('cup',250),det('cup',950)]); ids=[x.track_id for x in initial]
for j in range(1,21): result=t.update([det('cup',250+j*5),det('cup',950-j*5)])
check('Two identical objects move within own halves', [x.track_id for x in result]==ids and [x.player_id for x in result]==[1,2])
for _ in range(12): result=t.update([])
check('Tracks survive 12 missed frames',len(result)==2)
check('Tracks expire on frame 13',not t.update([]))
t=ObjectTracker(); t.update([det('cup',620)]); result=t.update([det('cup',660)])
check('Single object crossing divider does not create ghost player',len(result)==1, str([(x.player_id,x.track_id,x.missed_count) for x in result]))
r=GameRulesEngine(); s=r.update(result,now=0); check('Single crossing object cannot start 2-player battle',s.state==config.STATE_WAITING_FOR_PLAYERS,s.state)
f=ObjectFinder(use_mock=True); ds=[det('cup',250),det('book',450)]
with patch.object(f,'_detect_mock',return_value=ds):
    for _ in range(7): f.detect(blank.copy())
with patch.object(f,'_detect_mock',return_value=ds[::-1]): out=f.detect(blank.copy())
check('Label smoothing independent of detection list order',[d.class_name for d in out]==['book','cup'],str([(d.class_name,d.bbox) for d in out]))
# Evolution and rarity
tr=tracks(det('cup',250),det('book',350),det('apple',900)); evo=EvolutionDetector()
for _ in range(5): out=evo.process(tr)
check('No evolution before 6 frames',not any(x.is_evolved for x in out))
out=evo.process(tr); check('Evolution after 6 nearby frames',sum(x.is_evolved for x in out)==1 and len(out)==2)
evo=EvolutionDetector(); tr[1].missed_count=5
for _ in range(6): out=evo.process(tr)
check('Missed object cannot trigger evolution',not any(x.is_evolved for x in out))
tr=tracks(det('cup',250)); rare=RareMonsterClassifier(); gold=np.zeros_like(blank); gold[:]=(0,220,255)
for _ in range(4): rare.classify(gold,tr)
check('Rare classification waits for 5 votes',not tr[0].is_rare)
rare.classify(gold,tr); check('Rare confirmed on fifth vote',tr[0].is_rare)
tr=tracks(det('cup',250)); tr[0].missed_count=1; rare=RareMonsterClassifier()
for _ in range(5): rare.classify(gold,tr)
check('Missed object cannot gain rare status',not tr[0].is_rare)
# Battle state
r,tr=battle(); check('Faster monster starts',r.active_player==1)
check('Attack accepted',r.handle_action('1',now=1) and r.p2.hp<r.p2.max_hp)
check('Input blocked during animation',not r.handle_action('1',now=1.1))
r.update(tr,now=2); check('Turn switches',r.active_player==2)
check('Guard accepted',r.handle_action('2',now=2) and r.p2.is_guarding)
r.update(tr,now=3); r.p1.hp=50; check('Heal accepted',r.handle_action('3',now=3) and r.p1.hp==76)
r.update(tr,now=4); check('HP stays below maximum',r.p1.hp<=r.p1.max_hp)
r,tr=battle(); r.update([],now=1); check('Battle pauses when both tracks lost',not r.handle_action('1',now=2),r.state)
r,tr=battle(); tr[0].class_name='book'; r.update(tr,now=1); check('Battle sprite and active species agree after object substitution',r.p1.species_key==tr[0].class_name, f'{r.p1.species_key} vs {tr[0].class_name}')
r,tr=battle(); r.p2.hp=1; r.handle_action('1',now=1); r.update(tr,now=2); check('Attack at 1 HP ends battle',r.winner_player_id==1 and r.state==config.STATE_GAME_OVER)
r.reset(); check('Reset clears battle',r.p1 is None and r.p2 is None and r.state==config.STATE_WAITING_FOR_PLAYERS)
r,tr=battle(); r.p2.hp=1; r.handle_action('1',now=1); tr[1].is_rare=True; r.update(tr,now=2); check('Rare upgrade cannot revive defeated monster',r.p2.hp==0 and r.state==config.STATE_GAME_OVER,f'HP={r.p2.hp}, {r.state}')
# Rendering and integration
artist=MonsterArtist(); valid=[]
for c in config.ALLOWED_CLASSES:
    s=artist._get_sprite(c); valid.append(s.shape==(220,220,4) and s[:,:,3].min()==0 and s[:,:,3].max()>0)
check('All six PNG sprites load with alpha',all(valid),str(valid))
with tempfile.TemporaryDirectory() as td:
    f=ObjectFinder(use_mock=True); t=ObjectTracker(); rare=RareMonsterClassifier(); evo=EvolutionDetector(); r=GameRulesEngine(); p=PokedexCollection(str(pathlib.Path(td)/'p.json'),str(pathlib.Path(td)/'p.csv'))
    winner=None; frames=0
    for i in range(80):
        im=create_mock_desk_frame(1280,720); tr=evo.process(rare.classify(im,t.update(f.detect(im)))); p.record_tracks(tr); snap=r.update(tr,now=i)
        img=artist.render(im,tr,snap,30,f.backend); frames+=1
        if snap.state==config.STATE_GAME_OVER:
            winner=snap.p1 if snap.winner_player_id==1 else snap.p2; p.record_win(winner); break
        r.handle_action('1',now=i)
    check('Integrated mock battle finishes and renders',winner is not None and img.shape==(720,1280,3),f'{frames} frames, winner P{winner.player_id if winner else "?"}')
    reload=PokedexCollection(p.json_path,p.csv_path)
    check('JSON/CSV persistence and winner saved',reload.total_discovered()>0 and sum(int(v['wins']) for v in reload.entries.values())==1)
    if len(sys.argv)>2: cv2.imwrite(sys.argv[2],img)
# Additional final delivery regressions
from live_accuracy_test import score_sample, schedule
m = run_offline_evaluation()
check('Paired synthetic evaluation covers 15 objects and 300 observations',m['objects_tested']==15 and m['total_frames']==300)
check('Paired synthetic plan targets met',m['accuracy_pct']>90 and m['flicker_rate_pct']<10 and m['jump_rate_pct']==0,str(m))
t = ObjectTracker(); old=t.update([det('cup',250)])[0].track_id; t.reset(); new=t.update([det('cup',250)])[0].track_id
check('Track IDs not reused after reset',new>old)
check('Live score counts correct class and side',score_sample([det('cup',250)],'cup',1,1280)==(1,1,.9))
check('Live score rejects wrong side, wrong class and blank',all(score_sample(ds,'cup',1,1280)[0]==0 for ds in ([det('cup',900)],[det('book',250)],[])))
check('Live schedule covers all six classes and 300 samples',len(schedule())==300 and {r['class_name'] for r in schedule()}==set(config.ALLOWED_CLASSES))

print('=== Pairwise balance, 500 battles per pair ===')
for a,b in itertools.combinations(config.ALLOWED_CLASSES,2):
    rng=random.Random(42); win=sum(_simulate_single_battle(a,b,rng)==a for _ in range(500))/5
    print(f'{a:10s} vs {b:10s}: {win:5.1f}% / {100-win:5.1f}%')
print(f'=== Independent checks: {passed} PASS, {failed} FAIL, {skipped} SKIP ===')

raise SystemExit(1 if failed else 0)
