import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from aiohttp import WSMsgType, web

from rl.trainer import SnakeTrainer

def cli_value(flag):
    if flag in sys.argv:
        index = sys.argv.index(flag)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return None


def requested_device():
    return cli_value('--device') or os.environ.get('SNAKE_DEVICE', 'cpu')


ROOT = Path(__file__).parent.resolve()
trainer = SnakeTrainer(device=requested_device())
clients = set()


async def index(request):
    return web.FileResponse(ROOT / 'index.html')


async def static_file(request):
    filename = request.match_info['filename']

    if not filename or '/' in filename or '\\' in filename or filename.startswith('.'):
        raise web.HTTPNotFound()

    path = (ROOT / filename).resolve()
    if path.parent != ROOT or not path.is_file():
        raise web.HTTPNotFound()

    return web.FileResponse(path)


async def broadcast(message=None):
    if not clients:
        return

    if message is None:
        message = trainer.snapshot()

    payload = json.dumps(message)
    disconnected = []

    for websocket in list(clients):
        try:
            await websocket.send_str(payload)
        except Exception:
            disconnected.append(websocket)

    for websocket in disconnected:
        clients.discard(websocket)


async def websocket_handler(request):
    websocket = web.WebSocketResponse(heartbeat=20)
    await websocket.prepare(request)
    clients.add(websocket)
    await websocket.send_str(json.dumps(trainer.snapshot()))

    try:
        async for message in websocket:
            if message.type != WSMsgType.TEXT:
                continue

            try:
                command = json.loads(message.data)
            except json.JSONDecodeError:
                continue

            command_type = command.get('type')

            if command_type == 'toggle':
                trainer.set_running(not trainer.running)
            elif command_type == 'start':
                trainer.set_running(True)
            elif command_type == 'pause':
                trainer.set_running(False)
            elif command_type == 'speed':
                trainer.set_speed(command.get('value', trainer.speed))
            elif command_type == 'reset_episode':
                trainer.reset_episode()

            await broadcast()
    finally:
        clients.discard(websocket)

    return websocket


def run_training_steps(count):
    terminal_events = {'wall', 'self', 'timeout', 'win', 'restarted'}
    snapshot = None
    last_event = None
    terminal_event = None

    for _ in range(count):
        snapshot = trainer.step()
        last_event = snapshot.get('event')
        if last_event in terminal_events and terminal_event is None:
            terminal_event = last_event

    if terminal_event is not None:
        snapshot = dict(snapshot)
        snapshot['event'] = terminal_event
        return snapshot, terminal_event

    return snapshot, last_event


async def training_loop():
    last_broadcast = 0.0
    step_carry = 0.0
    batch_interval = 0.1
    terminal_events = {'wall', 'self', 'timeout', 'win', 'restarted'}

    while True:
        if not trainer.running:
            step_carry = 0.0
            await asyncio.sleep(0.05)
            continue

        step_started = time.perf_counter()
        speed = trainer.speed
        step_carry += speed * batch_interval
        steps_per_iteration = int(step_carry)
        step_carry -= steps_per_iteration

        if steps_per_iteration == 0:
            await asyncio.sleep(batch_interval)
            continue

        snapshot, event = await asyncio.to_thread(run_training_steps, steps_per_iteration)

        now = time.perf_counter()

        if clients and (now - last_broadcast >= 1 / 20 or event in terminal_events):
            await broadcast(snapshot)
            last_broadcast = now

        elapsed = time.perf_counter() - step_started
        await asyncio.sleep(max(0.0, batch_interval - elapsed))


async def start_background_tasks(app):
    app['training_task'] = asyncio.create_task(training_loop())


async def cleanup_background_tasks(app):
    app['training_task'].cancel()
    try:
        await app['training_task']
    except asyncio.CancelledError:
        pass

    if trainer.total_steps > 0:
        trainer.save_checkpoint()


def create_app():
    app = web.Application()
    app.router.add_get('/', index)
    app.router.add_get('/ws', websocket_handler)
    app.router.add_get('/{filename}', static_file)
    app.on_startup.append(start_background_tasks)
    app.on_cleanup.append(cleanup_background_tasks)
    return app


def main():
    parser = argparse.ArgumentParser(description='Snake RL training server')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=4173)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    web.run_app(create_app(), host=args.host, port=args.port)


if __name__ == '__main__':
    main()
