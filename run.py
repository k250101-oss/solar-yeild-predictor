from pathlib import Path
import sys

import uvicorn


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from src.api import app
    uvicorn.run(app, host="127.0.0.1", port=8000)
