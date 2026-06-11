"""
Bitcoin Risk Analytics — Start Dashboard Application
===================================================
Launches the Flask development web server for the dashboard.
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import create_app
from config.config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG

app = create_app()

if __name__ == "__main__":
    print(f"Starting Flask server on http://localhost:{FLASK_PORT}/ (host={FLASK_HOST}, debug={FLASK_DEBUG})")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
