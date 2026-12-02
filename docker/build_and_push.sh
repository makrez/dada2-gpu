#!/usr/bin/env bash
#
# Build (and optionally push) the dada2-gpu container image.
#
# By default this only builds and tags :0.1.2 and :latest locally. Pushing both
# tags requires the explicit --push flag:
#
#   docker/build_and_push.sh            # build + tag only
#   docker/build_and_push.sh --push     # build + tag + push both tags
#
# Image coordinates can be overridden with the IMAGE_REPO / IMAGE_TAG env vars.
set -euo pipefail

IMAGE_REPO="${IMAGE_REPO:-makrezdocker/dada2-gpu}"
IMAGE_TAG="${IMAGE_TAG:-0.1.2}"

PUSH=0
for arg in "$@"; do
  case "$arg" in
    --push) PUSH=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

# Resolve the repo root (parent of this script's directory).
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

git_rev="unknown"
if command -v git >/dev/null 2>&1; then
  git_rev="$(git -C "${repo_root}" rev-parse HEAD 2>/dev/null || echo unknown)"
fi
build_date="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

echo "Building ${IMAGE_REPO}:${IMAGE_TAG} and :latest (revision ${git_rev})"
docker build \
  --file "${repo_root}/docker/Dockerfile" \
  --tag "${IMAGE_REPO}:${IMAGE_TAG}" \
  --tag "${IMAGE_REPO}:latest" \
  --build-arg "VERSION=${IMAGE_TAG}" \
  --build-arg "GIT_REV=${git_rev}" \
  --build-arg "BUILD_DATE=${build_date}" \
  "${repo_root}"

if [[ "${PUSH}" -eq 1 ]]; then
  echo "Pushing ${IMAGE_REPO}:${IMAGE_TAG} and ${IMAGE_REPO}:latest"
  docker push "${IMAGE_REPO}:${IMAGE_TAG}"
  docker push "${IMAGE_REPO}:latest"
else
  echo "Built locally. Re-run with --push to push ${IMAGE_REPO}:${IMAGE_TAG} and :latest."
fi
