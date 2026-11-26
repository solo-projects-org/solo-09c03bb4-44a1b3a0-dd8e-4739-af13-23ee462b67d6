"""WSGI entry point for Gunicorn or ``python wsgi.py``."""

import os

from app.server import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
