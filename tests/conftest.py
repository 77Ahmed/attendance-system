import sys
from pathlib import Path

# make `import smart_attendance` work no matter where pytest is started from
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
