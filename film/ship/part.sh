# part.sh I N: one runner's share of the shot from the ship, graded, to ../out
set -e; sudo apt-get install -y -qq libxrender1 libxi6 libxkbcommon0 libsm6 libxfixes3 libxxf86vm1 libgl1 libegl1 > /dev/null; pip install -q bpy==5.1.2
A=$(( 243 * $1 / $2 )); B=$(( 243 * ($1 + 1) / $2 )); python ship/fetch_ship.py 4k; python ship/sail.py $A $B 1 32 80 data/ship/f | grep -E "frame|Error"
python -c "
import glob,os,sys,cv2; sys.path.insert(0,'ship'); from grade import grade
for p in sorted(glob.glob('data/ship/f/*.png')): im=grade(p,int(p[-8:-4])); cv2.imwrite('../out/'+os.path.basename(p)[:-4]+'.jpg',cv2.resize(im,(1080,1920),interpolation=cv2.INTER_LANCZOS4)[...,::-1],[1,96])"
