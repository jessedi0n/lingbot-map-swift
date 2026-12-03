#!/bin/sh
# Downloads the LingBot-Map v1 Core ML model (11 stages: 224 px MLState live streaming + 392 px detail)
# from this repository's GitHub release into Examples/Scanner/App/LingBotMapV1.
# Override the source with LINGBOT_MODELS_REPO=owner/name or LINGBOT_MODELS_TAG=models-v1.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
DETECTED="$(printf '%s' "$REMOTE" | sed -E 's#^(https://github.com/|git@github.com:)##; s#\.git$##')"
REPO="${LINGBOT_MODELS_REPO:-$DETECTED}"
TAG="${LINGBOT_MODELS_TAG:-models-v1}"

PACK="LingBotMapV1"
if [ -n "${1:-}" ]; then
    echo "Usage: $0" >&2
    exit 2
fi
ASSET="$PACK.zip"

if [ -z "$REPO" ]; then
    echo "Set LINGBOT_MODELS_REPO=owner/name or add a GitHub origin remote." >&2
    exit 1
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading $ASSET from $REPO ($TAG)…"
curl -fL --progress-bar "https://github.com/$REPO/releases/download/$TAG/$ASSET" -o "$TMP/$ASSET"
curl -fsL "https://github.com/$REPO/releases/download/$TAG/$ASSET.sha256" -o "$TMP/$ASSET.sha256"
(cd "$TMP" && shasum -a 256 -c "$ASSET.sha256")

rm -rf "$ROOT/Examples/Scanner/App/$PACK"
unzip -q "$TMP/$ASSET" -d "$ROOT/Examples/Scanner/App"
echo "Model installed in Examples/Scanner/App/$PACK."
