from uvicorn import run
from ragbot.settings import settings

if __name__ == "__main__":
    run("ragbot.app:app",  host="0.0.0.0", port=settings.APP_PORT, reload=settings.DEBUG)
