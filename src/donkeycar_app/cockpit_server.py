"""Local live cockpit for single-frame DonkeySim models."""
from base64 import b64encode
import json
import logging
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Event, Lock, Thread

from donkeycar_app.drive import run_drive
from donkeycar_app.steering_models import GlobalSteeringResNet, SpatialSteeringResNet
from mydezero import cuda

SITE = Path(__file__).with_name("cockpit")
FAMILIES = {"spatial_9728": SpatialSteeringResNet, "global_2048": GlobalSteeringResNet}


class Cockpit:
    def __init__(self):
        root = Path("models/donkeycar")
        self.models = {p.relative_to(root).as_posix(): (p, cls)
                       for family, cls in FAMILIES.items()
                       for p in sorted(root.glob(f"resnet50_single_frame_{family}-*/*.npz"))
                       if not p.name.endswith(".partial.npz")}
        self.changed = Condition()
        self.control = Lock()
        self.stop = Event()
        self.worker = None
        self.state = dict(status="Ready", active=False)

    def publish(self, **changes):
        with self.changed:
            self.state = {**self.state, **changes}
            self.changed.notify_all()

    def start(self, key):
        with self.control:
            if self.worker and self.worker.is_alive():
                raise RuntimeError("Drive already active")
            self.stop.clear()
            self.publish(status="Loading checkpoint", active=True, model=key, image=None, metrics={})
            self.worker = Thread(target=self.drive, args=self.models[key], daemon=True)
            self.worker.start()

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
            status = run_drive(model.steer, log_prefix=log_prefix, stop_event=self.stop, on_step=publish_step)
        except SystemExit:
            status = "DonkeySim telemetry stopped. See the server log."
        except Exception as error:
            status = str(error)
            logging.exception("Drive failed")
        finally:
            self.publish(status=status, active=False)


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        cockpit = self.server.cockpit
        if self.path == "/models":
            body = json.dumps(list(cockpit.models)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/live":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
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

    def do_POST(self):
        host = self.headers.get("Host")
        if host not in {"127.0.0.1:8765", "localhost:8765"} or self.headers.get("Origin") != f"http://{host}":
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
            except RuntimeError:
                return self.send_error(409, "Drive already active")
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
            server.cockpit.stop.set()
            if server.cockpit.worker:
                server.cockpit.worker.join()
