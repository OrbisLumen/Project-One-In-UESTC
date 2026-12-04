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
from donkeycar_app.drive import brake_simulator, run_drive, simulator_environment, telemetry_connected
from donkeycar_app.steering_models import GlobalSteeringResNet, SpatialSteeringResNet
from donkeycar_app.window_stream import LOCAL_CAPTURE, capture_frames, find_donkeysim_window
from mydezero import cuda

SITE = Path(__file__).with_name("cockpit")
ROAD_SPLITS = Path(__file__).resolve().parents[2] / "examples/donkeycar/road-seed-splits.json"
FAMILIES = {"spatial_9728": SpatialSteeringResNet, "global_2048": GlobalSteeringResNet}
LOCAL_HOSTS = {"127.0.0.1:8765", "localhost:8765"}


class Cockpit:
    def __init__(self):
        root = Path("models/donkeycar")
        self.models = {p.relative_to(root).as_posix(): (p, cls)
                       for family, cls in FAMILIES.items()
                       for p in sorted(root.glob(f"resnet50_single_frame_{family}-*/*.npz"))
                       if not p.name.endswith(".partial.npz")}
        splits = json.loads(ROAD_SPLITS.read_text(encoding="utf-8"))
        self.excluded_seeds = {seed for group in ("train", "validation", "test") for seed in splits[group]}
        self.road_layout = None
        self.simulator = None
        self.connection = ExitStack()
        self.changed = Condition()
        self.control = Lock()
        self.stop = Event()
        self.worker = None
        self.state = dict(status="Ready", active=False, switching_road=False, road_seed=None)

    def publish(self, **changes):
        with self.changed:
            self.state = {**self.state, **changes}
            self.changed.notify_all()

    def disconnect_simulator(self):
        self.simulator = None
        self.connection.close()

    @contextmanager
    def simulator_session(self, *, verify_road=False):
        if self.simulator is not None and not telemetry_connected(self.simulator.unwrapped.viewer.client):
            self.disconnect_simulator()
        if self.simulator is None:
            # DonkeySim can ignore road generation after the original client disconnects.
            self.simulator = self.connection.enter_context(simulator_environment(stop_event=self.stop))
        viewer = self.simulator.unwrapped.viewer
        try:
            if verify_road and not self.stop.is_set():
                self.prepare_road(viewer.handler)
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

    def start(self, key):
        with self.control:
            if self.worker and self.worker.is_alive():
                raise RuntimeError("DonkeySim is already in use")
            self.stop.clear()
            self.publish(status="Loading checkpoint", active=True, model=key, image=None, metrics={})
            self.worker = Thread(target=self.drive, args=self.models[key], daemon=True)
            self.worker.start()

    def change_road(self):
        with self.control:
            if self.worker and self.worker.is_alive():
                raise RuntimeError("DonkeySim is already in use")
            blocked = self.excluded_seeds | {self.state["road_seed"]}
            seed = randrange(2**31)
            while seed in blocked:
                seed = randrange(2**31)
            self.stop.clear()
            self.publish(status="Switching road", switching_road=True, image=None, metrics={})
            self.worker = Thread(target=self.load_road, args=(seed,), daemon=True)
            self.worker.start()

    def load_road(self, seed):
        status = "Stopped"
        road_seed = self.state["road_seed"]
        try:
            with self.simulator_session() as env:
                if self.stop.is_set():
                    return
                handler = env.unwrapped.viewer.handler
                previous = sample_layout(handler)
                layout = rebuild_layout(handler, seed)
                if layout == previous:
                    raise LayoutMismatch("DonkeySim did not change the road. Restart DonkeySim and retry.")
            self.road_layout = layout
            road_seed, status = seed, "Road ready"
        except Exception as error:
            status = str(error)
            logging.exception("Road change failed")
        finally:
            self.publish(status=status, switching_road=False, road_seed=road_seed)

    def prepare_road(self, handler):
        if self.road_layout is None or sample_layout(handler) == self.road_layout:
            return
        if rebuild_layout(handler, self.state["road_seed"]) != self.road_layout:
            raise LayoutMismatch("DonkeySim did not restore the selected road.")

    def drive(self, checkpoint, model_class):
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
            status = run_drive(model.steer, log_prefix=log_prefix, stop_event=self.stop, on_step=publish_step,
                               environment=self.simulator_session(verify_road=True))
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
                    raise ValueError
                key = json.loads(self.rfile.read(length))
                if not isinstance(key, str) or key not in cockpit.models:
                    raise ValueError
                cockpit.start(key)
            except ValueError:
                return self.send_error(400, "Select an available checkpoint")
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
