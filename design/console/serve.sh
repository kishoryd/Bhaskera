#!/bin/bash
# Serve the ExaAI console preview on this login node, reachable only through your SSH tunnel.
# Usage: bash ~/exaai-console-preview/serve.sh [port]     (default 8790)
# It stops when you close the SSH session or press Ctrl+C.
port=${1:-8790}
dir=$(cd "$(dirname "$0")" && pwd)
echo "ExaAI console preview on $(hostname -s), port $port. Open http://localhost:$port on your laptop."
echo "If the port is taken, run it again with another number, for example 8791, and use that in your ssh command too."
# Stops on its own after 4 hours, so a server is never left behind on the login node.
exec timeout 4h python3 -m http.server "$port" --bind 127.0.0.1 --directory "$dir"
