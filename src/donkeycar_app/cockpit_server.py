"""Local live cockpit for single-frame DonkeySim models."""
from base64 import b64encode
from contextlib import ExitStack, closing, contextmanager
import json
import logging
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import randrange
from threading import Condition, Event, Lock, Thread

from donkeycar_app.collect_seeded import LayoutMismatch, rebuild_layout, sample_layout
from donkeycar_app.drive import DEFAULT_MAX_STEPS, brake_simulator, run_drive, simulator_environment, telemetry_connected
from donkeycar_app.steering_models import GlobalSteeringResNet, SpatialSteeringResNet
from donkeycar_app.window_stream import LOCAL_CAPTURE, capture_frames, find_donkeysim_window
from mydezero import cuda

SITE = Path(__file__).with_name("cockpit")
ROAD_SPLITS = Path(__file__).resolve().parents[2] / "examples/donkeycar/road-seed-splits.json"
FAMILIES = {"spatial_9728": SpatialSteeringResNet, "global_2048": GlobalSteeringResNet}
LOCAL_HOSTS = {"127.0.0.1:8765", "localhost:8765"}
MAX_ROAD_SEED = 2**31 - 1


class Cockpit:
    def __init__(self):
        root = Path("models/donkeycar")
        self.models = {p.relative_to(root).as_posix(): (p, cls)
                       for family, cls in FAMILIES.items()
                       for p in sorted(root.glob(f"resnet50_single_frame_{family}-*/*.npz"))
                       if not p.name.endswith(".partial.npz")}
        try:
            splits = json.loads(ROAD_SPLITS.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not load the road seed splits from {ROAD_SPLITS}: {error}") from error
        self.excluded_seeds = {seed for group in ("train", "validation", "test") for seed in splits[group]}
        self.road_layout = None
        self.simulator = None
        self.connection = ExitStack()
        self.changed = Condition()
        self.control = Lock()
        self.stop = Event()
        self.worker = None
        self.state = dict(status="Ready", active=False, switching_road=False, road_seed=None, max_steps=DEFAULT_MAX_STEPS)

    def publish(self, **changes):
        with self.changed:
            self.state = {**self.state, **changes}
            self.changed.notify_all()

    def disconnect_simulator(self):
        self.simulator = None
        self.connection.close()

    @contextmanager
    def simulator_session(self, *, road_seed=None):
        if self.simulator is not None and not telemetry_connected(self.simulator.unwrapped.viewer.client):
            self.disconnect_simulator()
        if self.simulator is None:
            # DonkeySim can ignore road generation after the original client disconnects.
            self.simulator = self.connection.enter_context(simulator_environment(stop_event=self.stop))
        viewer = self.simulator.unwrapped.viewer
        try:
            if road_seed is not None and not self.stop.is_set():
                self.prepare_road(viewer.handler, road_seed)
            yield self.simulator
        except (ConnectionError, TimeoutError, SystemExit):
            self.disconnect_simulator()
            raise
        finally:
            if self.simulator is not None:
                if viewer.handler.loaded and telemetry_connected(viewer.client):
                    brake_simulator(viewer)
                else:
                    self.disconnect_simulator()

    def random_road_seed(self):
        blocked = self.excluded_seeds | {self.state["road_seed"]}
        seed = randrange(MAX_ROAD_SEED + 1)
        while seed in blocked:
            seed = randrange(MAX_ROAD_SEED + 1)
        return seed

    def start(self, key, *, max_steps=DEFAULT_MAX_STEPS, road_seed=None):
        with self.control:
            if self.worker and self.worker.is_alive():
                raise RuntimeError("DonkeySim is already in use")
            if road_seed is None:
                road_seed = self.random_road_seed()
            self.stop.clear()
            self.publish(status="Loading checkpoint", active=True, model=key, image=None, metrics={}, max_steps=max_steps)
            self.worker = Thread(target=self.drive, args=(*self.models[key], max_steps, road_seed), daemon=True)
            self.worker.start()

    def change_road(self):
        with self.control:
            if self.worker and self.worker.is_alive():
                raise RuntimeError("DonkeySim is already in use")
            seed = self.random_road_seed()
            self.stop.clear()
            self.publish(status="Switching road", switching_road=True, image=None, metrics={})
            self.worker = Thread(target=self.load_road, args=(seed,), daemon=True)
            self.worker.start()

    def load_road(self, seed):
        status = "Stopped"
        try:
            with self.simulator_session(road_seed=seed):
                if self.stop.is_set():
                    return
            status = "Road ready"
        except Exception as error:
            status = str(error)
            logging.exception("Road change failed")
        finally:
            self.publish(status=status, switching_road=False)

    def prepare_road(self, handler, seed):
        previous = sample_layout(handler)
        expected = self.road_layout if seed == self.state["road_seed"] else None
        if expected is not None and previous == expected:
            return
        layout = rebuild_layout(handler, seed)
        if expected is not None and layout != expected:
            raise LayoutMismatch("DonkeySim did not restore the selected road.")
        if layout == previous:
            raise LayoutMismatch("DonkeySim did not change the road. Restart DonkeySim and retry.")
        self.road_layout = layout
        self.publish(road_seed=seed)

    def drive(self, checkpoint, model_class, max_steps, road_seed):
        status = "Stopped"
        try:
            model = model_class()
            model.load_weights(checkpoint)
            if cuda.gpu_enable and cuda.cupy.is_available():
                model.to_gpu()
            if self.stop.is_set():
                return
            self.publish(status="Connecting to DonkeySim on 9091")

            def publish_step(image_path, metrics):
                self.publish(status="Driving", image=image_path, metrics=metrics)

            log_prefix = re.sub(r"[^A-Za-z0-9_-]", "_", f"{checkpoint.parent.name}-{checkpoint.stem}")
            status = run_drive(model.steer, max_steps=max_steps, log_prefix=log_prefix, stop_event=self.stop,
                               on_step=publish_step, environment=self.simulator_session(road_seed=road_seed))
        except SystemExit:
            status = "DonkeySim telemetry stopped. See the server log."
        except Exception as error:
            status = str(error)
            logging.exception("Drive failed")
        finally:
            self.publish(status=status, active=False)


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        cockpit = self.server.cockpit
        if self.path == "/models":
            body = json.dumps(list(cockpit.models)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/window-view":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"localCapture": LOCAL_CAPTURE}).encode())
        elif self.path == "/window-stream":
            self.stream_window()
        elif self.path == "/live":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            previous = None
            try:
                while True:
                    with cockpit.changed:
                        changed = cockpit.changed.wait_for(lambda: cockpit.state is not previous, timeout=10)
                        state = cockpit.state
                    if changed:
                        payload = state.copy()
                        if previous and state.get("image") is previous.get("image"):
                            payload.pop("image", None)
                        elif payload.get("image") is not None:
                            payload["image"] = b64encode(payload["image"].read_bytes()).decode("ascii")
                        packet = "data: " + json.dumps(payload) + "\n\n"
                        previous = state
                    else:
                        packet = ": keepalive\n\n"
                    self.wfile.write(packet.encode())
                    self.wfile.flush()
            except OSError:
                return
        else:
            super().do_GET()

    def stream_window(self):
        if self.headers.get("Host") not in LOCAL_HOSTS or self.headers.get("Sec-Fetch-Site") != "same-origin":
            return self.send_error(403)
        if not LOCAL_CAPTURE:
            return self.send_error(501)
        self.connection.settimeout(5)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            hwnd = find_donkeysim_window()
            if hwnd is None:
                message = "请先打开 DonkeySim，并保持窗口未最小化。"
            else:
                try:
                    with closing(capture_frames(hwnd)) as frames:
                        for jpeg in frames:
                            self.wfile.write(b"data: " + b64encode(jpeg) + b"\n\n")
                            self.wfile.flush()
                    message = "DonkeySim 窗口已关闭。"
                except TimeoutError:
                    message = "窗口没有新画面。请恢复 DonkeySim 窗口后重试。"
                except (ImportError, RuntimeError):
                    logging.exception("DonkeySim window capture failed")
                    message = "无法捕获 DonkeySim 窗口。请查看本地服务日志。"
            self.wfile.write(f"event: capture-error\ndata: {message}\n\n".encode())
        except OSError:
            return

    def do_POST(self):
        host = self.headers.get("Host")
        if host not in LOCAL_HOSTS or self.headers.get("Origin") != f"http://{host}":
            return self.send_error(403)
        cockpit = self.server.cockpit
        if self.path == "/start":
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 2048:
                    raise ValueError("Expected drive options")
                options = json.loads(self.rfile.read(length))
                if isinstance(options, str):
                    options = {"model": options, "road_seed": cockpit.state["road_seed"]}
                if not isinstance(options, dict):
                    raise ValueError("Expected drive options")
                key = options.get("model")
                if not isinstance(key, str) or key not in cockpit.models:
                    raise ValueError("Select an available checkpoint")
                max_steps = options.get("max_steps", DEFAULT_MAX_STEPS)
                if type(max_steps) is not int or not 1 <= max_steps < 2**53:
                    raise ValueError("Use a positive integer for max_steps")
                road_seed = options.get("road_seed")
                if road_seed is not None and (type(road_seed) is not int or not 0 <= road_seed <= MAX_ROAD_SEED):
                    raise ValueError("Use an integer road seed between 0 and 2147483647")
                cockpit.start(key, max_steps=max_steps, road_seed=road_seed)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self.send_error(400, "Invalid drive options")
            except ValueError as error:
                return self.send_error(400, str(error))
            except RuntimeError as error:
                return self.send_error(409, str(error))
        elif self.path == "/change-road":
            try:
                cockpit.change_road()
            except RuntimeError as error:
                return self.send_error(409, str(error))
        elif self.path == "/stop":
            cockpit.stop.set()
        else:
            return self.send_error(404)
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), partial(Handler, directory=SITE)) as server:
        server.cockpit = Cockpit()
        print("Cockpit: http://127.0.0.1:8765/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.cockpit.stop.set()
            if server.cockpit.worker:
                server.cockpit.worker.join()
            server.cockpit.disconnect_simulator()
