import uvicorn

from src.config.settings import settings


def main():
    uvicorn.run(app="src.app:app", host=settings.app_host, port=settings.app_port,
                reload=settings.debug, access_log=False)


if __name__ == "__main__":
    main()
