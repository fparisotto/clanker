port := "8100"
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

# Serve Ternary Bonsai 2.5 27B Q2_0 on llama.cpp (Vulkan).
serve-llama-bonsai: dirs
  podman compose -f engines/llama/compose.yaml run --rm --service-ports --name clanker-llama-bonsai bonsai

# Serve Swift 1.5 Qwen3.8-27B IQ3_S with its MTP head on llama.cpp (Vulkan).
serve-llama-swift27b: dirs
  podman compose -f engines/llama/compose.yaml run --rm --service-ports --name clanker-llama-swift27b swift27b

# Download Qwen3.8-27B IQ3R-S-V4 for radiance and validate radiance.yaml.
setup-radiance-qwen: dirs
  @just fetch {{hf}}/StillDeadcode/qwen3.8-27b-iqr-v4/resolve/e5f1b3ef70741d705a64a28b852acf3fcefcead7/qwen3.8-27b-iq3r-s-v4.rad \
    {{radiance_models}}/qwen3.8-27b-iq3r-s-v4.rad cac179933e3f663ba2d60f104a451be327f3657643eb087d30fd8129112cf610
  podman compose -f engines/radiance/compose.yaml run --rm qwen --config /etc/radiance/radiance.yaml --check

# Serve Qwen3.8-27B IQ3R-S-V4 on radiance (ROCm).
serve-radiance-qwen: setup-radiance-qwen
  podman compose -f engines/radiance/compose.yaml run --rm --name clanker-radiance-qwen qwen

# Download Swift Inkling 2 Mini IQ4R-V4 for radiance and validate swift-inkling.yaml.
setup-radiance-swiftinkling: dirs
  @just fetch {{hf}}/TooSlow79/swift-inkling-2-mini-iq4r-v4/resolve/6bd33cafae31c73d4ad3a42db5d965543c7a96f3/swift-inkling-2-mini-iq4r-v4.rad \
    {{radiance_models}}/swift-inkling-2-mini-iq4r-v4.rad 12ad51b549f3e2f170ce454e3aeef06ed03bb265b46f2ac7322e3b0f92718f97
  podman compose -f engines/radiance/compose.yaml run --rm swift-inkling --config /etc/radiance/inkling.yaml --check

# Serve Swift Inkling 2 Mini IQ4R-V4 on radiance (ROCm).
serve-radiance-swiftinkling: setup-radiance-swiftinkling
  podman compose -f engines/radiance/compose.yaml run --rm --name clanker-radiance-swiftinkling swift-inkling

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

# The names, revision and hashes are Strata's (qwen4_family.py): the n-gram table is the same file
# in every quant, under the UD-Q4_K_XL name.
# Download Qwen4-35B-A3B UD-IQ3_XXS for Strata.
setup-strata-qwen4: dirs
  #!/usr/bin/env bash
  set -euo pipefail
  src={{hf}}/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c
  dst={{strata_models}}/qwen4-35b-a3b
  just fetch "$src/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" "$dst/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" 5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb mark
  just fetch "$src/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" "$dst/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 mark

# Serve Qwen4-35B-A3B UD-IQ3_XXS on Strata (ROCm).
serve-strata-qwen4: setup-strata-qwen4
  podman compose -f engines/strata/compose.yaml run --rm --service-ports --name clanker-strata-qwen4 qwen4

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
