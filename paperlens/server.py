"""Serve the workbench and honor the project's local stop request."""
import argparse
import asyncio
from pathlib import Path

import uvicorn


async def run(port, stop_file, app="paperlens.app:app"):
    config = uvicorn.Config(app, host="127.0.0.1", port=port,
                            timeout_graceful_shutdown=15, proxy_headers=False)
    server = uvicorn.Server(config)

    async def stop_monitor():
        while not server.should_exit:
            if stop_file.is_file():
                server.should_exit = True
                return
            await asyncio.sleep(0.25)

    monitor = asyncio.create_task(stop_monitor())
    try:
        await server.serve()
    finally:
        monitor.cancel()
        stop_file.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.port, args.stop_file))
