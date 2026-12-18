#!/usr/bin/env bash
# Download the audio track of one or more Fathom calls.
#
# Usage:   ./fathom-audio.sh <call-id-or-url> [more ids/urls ...]
# Example: ./fathom-audio.sh 123456789 "https://fathom.video/calls/123456789?forceWeb=true"
#
# Auth: Fathom's download endpoint needs your logged-in session. Export your
# fathom.video cookies once in Netscape format (e.g. with a "cookies.txt"
# browser extension while on fathom.video) and save them to
# ~/.config/fathom/cookies.txt, or point FATHOM_COOKIES at another file.
#
# Env overrides:
#   FATHOM_COOKIES  cookie file             (default: ~/.config/fathom/cookies.txt)
#   OUT_DIR         where audio is written  (default: ./audio)
#   KEEP_VIDEO=1    keep the intermediate video file
#   FORMAT=mp3      re-encode to mp3 instead of copying the original audio (m4a)

set -euo pipefail

COOKIES="${FATHOM_COOKIES:-$HOME/.config/fathom/cookies.txt}"
OUT_DIR="${OUT_DIR:-./audio}"
FORMAT="${FORMAT:-m4a}"

[[ $# -ge 1 ]] || { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ -r "$COOKIES" ]] || { echo "Cookie file not found: $COOKIES" >&2; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required (brew install ffmpeg)" >&2; exit 1; }

mkdir -p "$OUT_DIR"
failures=0

for input in "$@"; do
  id="$(printf '%s' "$input" | grep -oE '[0-9]{6,}' | head -1 || true)"
  if [[ -z "$id" ]]; then
    echo "Skipping '$input': no call id found" >&2; failures=$((failures + 1)); continue
  fi

  video="$OUT_DIR/$id.video.tmp"
  audio="$OUT_DIR/$id.$FORMAT"
  echo "[$id] downloading..."

  # The endpoint 302-redirects to a signed storage URL; -L follows it.
  code="$(curl -sS -L -b "$COOKIES" --retry 3 --retry-delay 2 \
          -o "$video" -w '%{http_code}' \
          "https://fathom.video/calls/$id/download" || true)"

  if [[ "$code" != "200" ]]; then
    echo "[$id] failed (HTTP $code). A 401/403 usually means the cookie file is expired or not for this account." >&2
    rm -f "$video"; failures=$((failures + 1)); continue
  fi
  if head -c 64 "$video" | grep -qiE '<!doctype|<html'; then
    echo "[$id] got an HTML page instead of media (not logged in?)" >&2
    rm -f "$video"; failures=$((failures + 1)); continue
  fi

  echo "[$id] extracting audio -> $audio"
  if [[ "$FORMAT" == "mp3" ]]; then
    ffmpeg -nostdin -loglevel error -y -i "$video" -vn -c:a libmp3lame -q:a 2 "$audio"
  else
    # Copy the existing AAC stream; fall back to re-encoding if copy is not possible.
    ffmpeg -nostdin -loglevel error -y -i "$video" -vn -c:a copy "$audio" \
      || ffmpeg -nostdin -loglevel error -y -i "$video" -vn -c:a aac -b:a 128k "$audio"
  fi

  [[ -n "${KEEP_VIDEO:-}" ]] && mv "$video" "$OUT_DIR/$id.mp4" || rm -f "$video"
  echo "[$id] done: $audio"
done

exit $((failures > 0))
