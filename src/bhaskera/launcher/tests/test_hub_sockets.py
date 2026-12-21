"""Links to job services are socket files only their owner can open (ray_hub.connection, Hub sock_dir)."""
import http.server
import os
import socket
import socketserver
import stat
import threading

from bhaskera.launcher import ray_hub


class _Fake:
    def poll(self):
        return None

    def terminate(self):
        pass

    def wait(self, timeout=None):
        return 0


def test_links_listen_on_private_socket_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    d = ray_hub.private_socket_dir()
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    seen = []
    hub = ray_hub.Hub(lambda: [{"id": "77", "name": "t", "nodes": "n1"}, {"id": "78", "name": "s", "nodes": "n2", "kind": "serve"}],
                      lambda nodes: nodes, lambda head, a, b: ["ssh", a, b, head], spawn=lambda cmd: seen.append(cmd) or _Fake(),
                      serve_forward_cmd=lambda head, a, b: ["ssh", a, str(b), head], sock_dir=d)
    added, _ = hub.refresh()
    train = hub.link("77")
    assert train.ray_port.startswith(d) and train.ray_port.endswith("-77-ray.sock") and train.grafana_port.endswith("-77-grafana.sock")
    assert hub.link("78").serve_port.endswith("-78-chat.sock")
    open(train.ray_port, "w").close()
    hub.close()
    assert not os.path.exists(train.ray_port), "a stopped link leaves no socket file behind"


def test_requests_go_through_a_socket_file(tmp_path):
    path = str(tmp_path / "svc.sock")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    class S(socketserver.UnixStreamServer):
        def get_request(self):
            req, _ = super().get_request()
            return req, ("local", 0)

    srv = S(path, H)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    c = ray_hub.connection(path, timeout=5)
    c.request("GET", "/health")
    r = c.getresponse()
    assert r.status == 200 and r.read() == b'{"ok": true}'
    srv.server_close()
    assert isinstance(ray_hub.connection(8080), ray_hub.http.client.HTTPConnection)
