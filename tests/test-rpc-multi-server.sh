#!/usr/bin/env bash
set -euo pipefail

server=$1
client=$2
port_a=$((40000 + $$ % 10000))
port_b=$((port_a + 1))
endpoint_a="127.0.0.1:${port_a}"
endpoint_b="127.0.0.1:${port_b}"
test_dir=$(mktemp -d)

cleanup() {
    kill "${pid_a:-}" "${pid_b:-}" 2>/dev/null || true
    rm -rf "$test_dir"
}
trap cleanup EXIT

wait_for_port() {
    local port=$1
    for _ in {1..2400}; do
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            return 0
        fi
        sleep 0.05
    done
    return 1
}

# the TOP_K alloc size check needs a device whose alloc size depends on src0, e.g. Metal
LLAMA_CACHE="$test_dir" "$server" -c --device "${TEST_RPC_DEVICE:-CPU}" --host 127.0.0.1 --port "$port_a" >"$test_dir/server-a.log" 2>&1 &
pid_a=$!
"$server" --device CPU --host 127.0.0.1 --port "$port_b" >"$test_dir/server-b.log" 2>&1 &
pid_b=$!
wait_for_port "$port_a"
wait_for_port "$port_b"

"$client" "$endpoint_a" "$endpoint_b" "$test_dir/rpc"

# a client that disconnects without reading its responses must not kill the server
{
    printf '\x0e\x18'; head -c 31 /dev/zero # HELLO
    for _ in {1..2000}; do printf '\x01\x04\0\0\0\0\0\0\0\0\0\0\0'; done # GET_ALIGNMENT
} >"$test_dir/requests"
cat "$test_dir/requests" >"/dev/tcp/127.0.0.1/$port_b"
sleep 1
(exec 3<>"/dev/tcp/127.0.0.1/$port_b")

# a failed accept must not stop the server
if command -v prlimit >/dev/null; then
    prlimit --pid "$pid_b" --nofile=3:
    (exec 3<>"/dev/tcp/127.0.0.1/$port_b") || true
    sleep 0.5
    prlimit --pid "$pid_b" --nofile=1024:
    wait_for_port "$port_b"
    kill -0 "$pid_b"
    if ! grep -q "Failed to accept client connection, retrying" "$test_dir/server-b.log"; then
        echo "no accept failed"
        exit 1
    fi
fi

# empty rows with a huge count must be rejected, not looped over
python3 - "$port_b" <<'EOF'
import socket, struct, sys
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=20)
def send(cmd, payload):
    s.sendall(bytes([cmd]) + struct.pack("<Q", len(payload)) + payload)
def recv():
    size = struct.unpack("<Q", s.recv(8, socket.MSG_WAITALL))[0]
    return s.recv(size, socket.MSG_WAITALL)
send(14, bytes(24)); recv() # HELLO
send(0, struct.pack("<IQ", 0, 4096)); buf = struct.unpack("<QQ", recv())[0] # ALLOC_BUFFER
send(3, struct.pack("<Q", buf)); base = struct.unpack("<Q", recv())[0] # BUFFER_GET_BASE
tensor = struct.pack("<QIQ4I4II16ii", 1, 0, buf, 16, 1, 1, 1, 4, 64, 64, 64, 0, *[0]*16, 0) + bytes(80) + struct.pack("<QQQ", 0, 0, base) + bytes(68)
send(19, tensor + struct.pack("<QQQQ", 0, 8, 2, 8)) # GET_TENSOR_2D
assert len(recv()) == 16
send(19, tensor + struct.pack("<QQQQ", 0, 0, 2**64 - 1, 0))
assert s.recv(1) == b"", "the server must drop the client"
s.close()
socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=20).close()
EOF

if grep -q "has a data pointer but no buffer" "$test_dir/server-b.log"; then
    cat "$test_dir/server-b.log"
    exit 1
fi
