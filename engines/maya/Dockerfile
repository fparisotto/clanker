# The toolchain of Maya's HIP build and its runtime: ROCm 7.2.1 (the version of Maya's own AMD validation)
# with hipBLAS, hipBLASLt, the complete rocWMMA headers and the gfx1201 device libraries. Maya's source,
# its build and its models stay on the host (compose.yaml mounts them); Maya's setup installs CMake,
# Ninja and its Python packages into the source tree's .venv.
FROM docker.io/rocm/dev-ubuntu-24.04:7.2.1-complete@sha256:3db551c4e1229aac1857ac44fcb6141bb749f41348eb572452f11279153c13c3

RUN apt-get update \
 && apt-get install -y --no-install-recommends git python3-venv ca-certificates \
 && rm -rf /var/lib/apt/lists/*
