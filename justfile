model := "bartowski/RadixArk_DaisyRose-27B-GGUF:IQ3_XXS"
ctx := "65536"
port := "8100"
mitm_port := "8101"

default:
  @just --list

llama-server:
  llama-server \
    -hf {{model}} \
    -dev Vulkan0 \
    -ngl 99 -c {{ctx}} \
    --cache-type-k q8_0 --cache-type-v q4_0 \
    -fa on --jinja --no-mmproj \
    -np 1 \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.00 \
    --host 127.0.0.1 --port {{port}}

# Example: just chat --show-reasoning
chat *args:
  cargo run -- --provider-url http://127.0.0.1:{{port}} {{args}} chat

# Run chat through mitmweb in reverse mode. Example: just chat-mitm --show-reasoning
chat-mitm *args:
  #!/usr/bin/env bash
  set -euo pipefail
  if command -v mitmweb >/dev/null; then
    mitmweb=mitmweb
  else
    mitmweb="$(nix build --no-link --print-out-paths nixpkgs#mitmproxy)/bin/mitmweb"
  fi
  umask 077
  state="${XDG_STATE_HOME:-$HOME/.local/state}/mitm-run"
  mkdir -p "$state"
  stamp="$(date +%Y%m%d-%H%M%S)-$$"
  log="$state/$stamp.log"
  flows="$state/$stamp.mitm"
  # setsid keeps Ctrl-C in the chat away from mitmweb.
  PYTHONUNBUFFERED=1 setsid "$mitmweb" \
    --mode "reverse:http://127.0.0.1:{{port}}@127.0.0.1:{{mitm_port}}" \
    --save-stream-file "$flows" >"$log" 2>&1 &
  mitm_pid=$!
  trap 'kill -INT "$mitm_pid" 2>/dev/null || true' EXIT
  for _ in $(seq 300); do
    if ! kill -0 "$mitm_pid" 2>/dev/null; then
      cat "$log" >&2
      exit 1
    fi
    grep -qs "Web server listening" "$log" && break
    sleep 0.1
  done
  sed -n 's/.*\(Web server listening at .*\)/\1/p' "$log" >&2
  echo "flows: $flows" >&2
  cargo run -- --provider-url http://127.0.0.1:{{mitm_port}} {{args}} chat

fmt:
  cargo fmt --all

lint:
  cargo clippy --all-targets --all-features

# Example: just test compaction
test *args:
  cargo test -p clanker {{args}}

check: fmt lint test

audit:
  cargo audit

install:
  #!/usr/bin/env bash
  set -euo pipefail
  cargo build --release --locked
  dest="$HOME/.local/bin"
  if [ -d "$dest" ]; then
    install -m 755 "${CARGO_TARGET_DIR:-target}/release/clanker" "$dest/clanker"
    echo "Installed $dest/clanker"
  else
    echo "Skip copy: $dest does not exist"
  fi

uninstall:
  rm -f "$HOME/.local/bin/clanker"
