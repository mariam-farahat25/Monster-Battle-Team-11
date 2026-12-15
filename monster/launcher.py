"""Windows-friendly launcher with visible errors and a diagnostic log."""
import os, sys, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)

def check():
    import cv2, numpy as np
    from modules.p01_object_finder import ObjectFinder
    print('Python:', sys.version.split()[0], '| OpenCV:', cv2.__version__, '| NumPy:', np.__version__)
    if hasattr(cv2, 'currentUIFramework') and not cv2.currentUIFramework():
        raise RuntimeError('OpenCV GUI unavailable. Install opencv-python (not headless).')
    finder=ObjectFinder()
    if finder.backend != 'yolo_onnx': raise RuntimeError('Missing YOLO model. Extract the entire ZIP.')
    finder.detect(np.zeros((480,640,3),np.uint8))
    print('PASS: model loaded and inference ran. Camera not tested by this check.')

def main():
    print('MONSTER BATTLE\n1 - Live game (camera)\n2 - Student 9 camera accuracy test\n3 - Demo (no camera)\n4 - Check installation and model\n5 - Offline test runner\n0 - Exit')
    while True:
        choice=input('\nChoose: ').strip()
        if choice=='0': return
        try:
            if choice in ('1','2'):
                if input('Everyone present agrees to camera use? (y/n): ').strip().lower()!='y': continue
                val=input('Camera number (Enter = automatic, 0/1/2 = manual): ').strip()
                idx=int(val) if val else None
                if choice=='1':
                    from main import run_game
                    run_game(camera_index=idx,require_camera=True)
                else:
                    from live_accuracy_test import run
                    run(idx)
            elif choice=='3':
                from main import run_game
                run_game(start_mock=True)
            elif choice=='4': check()
            elif choice=='5':
                import subprocess
                code=subprocess.call([sys.executable,'-m','modules.p09_test_runner'])
                if code: raise RuntimeError(f'Offline test exited with code {code}')
            else: print('Choose 0-5.')
        except Exception:
            msg=traceback.format_exc(); print(msg)
            (ROOT/'startup_error.txt').write_text(msg,encoding='utf-8')
            print('Send startup_error.txt if the problem persists.')

if __name__=='__main__':
    if '--check' in sys.argv: check()
    else: main()
