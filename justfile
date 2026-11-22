model := "bartowski/RadixArk_DaisyRose-27B-GGUF:IQ3_XXS"
ctx := "65536"
port := "8100"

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
