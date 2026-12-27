llamacpp_host := env("LLAMACPP_HOST", "localhost")
llamacpp_port := env("LLAMACPP_PORT", "8100")
mitm_port := "8101"
hf := "https://huggingface.co"
# Model weights, one directory per engine.
export CLANKER_STORAGE := env("CLANKER_STORAGE", "/data/clanker")
# All other engine data (state, keys, logs, source trees, builds), one directory per engine.
export CLANKER_STATE := env("CLANKER_STATE", env("XDG_DATA_HOME", env("HOME") / ".local/share") / "clanker")
radiance_models := CLANKER_STORAGE / "radiance/models"
strata_models := CLANKER_STORAGE / "strata/models"

export CLANKER_API_KEY := "silly-local-clanker-key"

# List the recipes.
default:
  @just --list

# serve-<engine>-<model>: runs its setup, then loads the model on the GPU and listens on port 8100.
# One server at a time: each one takes most of the VRAM.
# setup-<engine>-<model>: downloads the model once, without the GPU, and checks its SHA-256.

# Serve Swift 1.5 Qwen3.8-27B IQ3_S with its MTP head on llama.cpp (Vulkan).
serve-llama-swift27b: dirs
  podman compose -f engines/llama/compose.yaml run --rm --service-ports --name clanker-llama-swift27b swift27b

# Download Swift Inkling 2 Mini IQ4R-V4 for radiance and validate swift-inkling.yaml.
setup-radiance-swiftinkling: dirs
  @just fetch {{hf}}/TooSlow79/swift-inkling-2-mini-iq4r-v4/resolve/6bd33cafae31c73d4ad3a42db5d965543c7a96f3/swift-inkling-2-mini-iq4r-v4.rad \
    {{radiance_models}}/swift-inkling-2-mini-iq4r-v4.rad 12ad51b549f3e2f170ce454e3aeef06ed03bb265b46f2ac7322e3b0f92718f97
  podman compose -f engines/radiance/compose.yaml run --rm swift-inkling --config /etc/radiance/inkling.yaml --check

# Serve Swift Inkling 2 Mini IQ4R-V4 on radiance (ROCm).
serve-radiance-swiftinkling: setup-radiance-swiftinkling
  podman compose -f engines/radiance/compose.yaml run --rm --name clanker-radiance-swiftinkling swift-inkling

# Download Swift Qwen4-35B-A3B IQ4R-V4 for radiance and validate swift-qwen4.yaml.
setup-radiance-swiftqwen4: dirs
  @just fetch {{hf}}/davetha/Swift-Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2/resolve/06629a28e64ac6db1e4b08f4d9003699a9c7305c/swift-qwen4-35b-a3b-iq4r-v4-df2.rad \
    {{radiance_models}}/swift-qwen4-35b-a3b-iq4r-v4-df2.rad e73cc289e663eab4da5800fa7145a9a9dc09377a20db5a029794c2d9ac14a740
  podman compose -f engines/radiance/compose.yaml run --rm swift-qwen4 --config /etc/radiance/swift-qwen4.yaml --check

# Serve Swift Qwen4-35B-A3B IQ4R-V4 on radiance (ROCm).
serve-radiance-swiftqwen4: setup-radiance-swiftqwen4
  podman compose -f engines/radiance/compose.yaml run --rm --name clanker-radiance-swiftqwen4 swift-qwen4

# Download Mistral 5 Nano IQ8R-RTN for radiance and validate mistral5-nano.yaml.
setup-radiance-mistral5nano: dirs
  @just fetch {{hf}}/StillDeadcode/mistral-5-nano-iq8r-rtn/resolve/a306a8d7d421d3bf1e27083e0341843e9950e331/mistral-5-nano-iq8r-rtn.rad \
    {{radiance_models}}/mistral-5-nano-iq8r-rtn.rad be890654dc21d9ca4970650c10ec5e19ca51053cc3f8bfa77937a3f72ff30073
  podman compose -f engines/radiance/compose.yaml run --rm mistral5-nano --config /etc/radiance/mistral5-nano.yaml --check

# Serve Mistral 5 Nano IQ8R-RTN on radiance (ROCm).
serve-radiance-mistral5nano: setup-radiance-mistral5nano
  podman compose -f engines/radiance/compose.yaml run --rm --name clanker-radiance-mistral5nano mistral5-nano

# Download Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS and its DFlash-2 drafter for Strata.
setup-strata-glimmer: dirs
  #!/usr/bin/env bash
  set -euo pipefail
  src={{hf}}/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1
  dst={{strata_models}}/glimmer
  just fetch "$src/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "$dst/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" 744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762 mark
  just fetch "$src/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" "$dst/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" c3e5501f312c505bd77debe4094e45a192aa7b06ec0d7e3a7a3ce0492b15d076 mark

# Serve Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS on Strata (ROCm).
serve-strata-glimmer: setup-strata-glimmer
  podman compose -f engines/strata/compose.yaml run --rm --service-ports --name clanker-strata-glimmer glimmer

# Download Swift 1.5 IQ3_XXS for Strata.
setup-strata-swift: dirs
  #!/usr/bin/env bash
  set -euo pipefail
  src={{hf}}/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/99bb8f7f95c7aa7b24a36a7786a4f657b30f5d3d
  dst={{strata_models}}/swift-IQ3_XXS
  f=Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS
  just fetch "$src/$f-00001-of-00002.gguf" "$dst/$f-00001-of-00002.gguf" 3bddaa667c750f63baca766df9433e1afd35a139f401c5ca5e7ff560ceff3d23 mark
  just fetch "$src/$f-00002-of-00002.gguf" "$dst/$f-00002-of-00002.gguf" b0b15f782af71eb471909d2f3313b2927c324962f86c084325c247cd411a0160 mark

# Serve Swift 1.5 IQ3_XXS on Strata (ROCm).
serve-strata-swift: setup-strata-swift
  podman compose -f engines/strata/compose.yaml run --rm --service-ports --name clanker-strata-swift swift

# Creates the host directories that the compose files mount.
[private]
dirs:
  @mkdir -p \
    "$CLANKER_STORAGE/llama/huggingface" \
    "$CLANKER_STORAGE/radiance/models" \
    "$CLANKER_STORAGE/strata/models" "$CLANKER_STORAGE/strata/mtp" "$CLANKER_STORAGE/strata/packs" \
    "$CLANKER_STATE/strata/Strata-data"

[private]
fetch url dest sha mark="":
  #!/usr/bin/env bash
  set -euo pipefail
  if [ ! -f "{{dest}}" ]; then
    mkdir -p "$(dirname "{{dest}}")"
    curl -fL --retry 5 -C - -o "{{dest}}.curl" "{{url}}"
    echo "{{sha}}  {{dest}}.curl" | sha256sum -c --quiet || { rm -f "{{dest}}.curl"; exit 1; }
    mv "{{dest}}.curl" "{{dest}}"
  fi
  if [ -n "{{mark}}" ] && [ ! -f "{{dest}}.done" ]; then printf 'sha256 %s' "{{sha}}" > "{{dest}}.done"; fi

# Chat with the running server. Example: just chat --show-reasoning
chat *args:
  cargo run -- --provider-url http://{{llamacpp_host}}:{{llamacpp_port}} {{args}} chat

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
    --mode "reverse:http://{{llamacpp_host}}:{{llamacpp_port}}@127.0.0.1:{{mitm_port}}" \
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

# Format the code.
fmt:
  cargo fmt --all

# Run clippy on all targets and features.
lint:
  cargo clippy --all-targets --all-features

# Run the tests. Example: just test compaction
test *args:
  cargo test -p clanker {{args}}

# Format, lint and test.
check: fmt lint test

# Check the dependencies for security advisories.
audit:
  cargo audit

# Build the release binary and install it to ~/.local/bin.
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

# Remove the binary from ~/.local/bin.
uninstall:
  rm -f "$HOME/.local/bin/clanker"
