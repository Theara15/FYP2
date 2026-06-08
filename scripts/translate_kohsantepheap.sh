#!/usr/bin/env bash
#
# Translate title + body fields of data/raw/kohsantepheap.jsonl from Khmer to
# English using the OpenAI API. Appends translated records (with new fields
# `title_en` and `body_en`) to a checkpoint file. Safe to re-run: already
# translated records (keyed by URL) are skipped.
#
# Requirements: bash, curl, jq, and the env var OPENAI_API_KEY.
#
# Usage:
#   export OPENAI_API_KEY=sk-...
#   ./scripts/translate_kohsantepheap.sh
#
# Optional env vars:
#   INPUT_FILE   default: data/raw/kohsantepheap.jsonl
#   OUTPUT_FILE  default: ${INPUT_FILE}.translate_checkpoint.jsonl
#   OPENAI_MODEL default: gpt-4o-mini
#   MAX_RETRIES  default: 5
#   SLEEP_BETWEEN default: 0   (seconds to sleep between API calls)

set -euo pipefail

# Auto-load .env from the project root if present (does not overwrite vars
# already set in the environment).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="${ENV_FILE:-$PROJECT_ROOT/.env}"
if [[ -f "$ENV_FILE" ]]; then
  while IFS= read -r env_line || [[ -n "$env_line" ]]; do
    [[ -z "$env_line" || "$env_line" =~ ^[[:space:]]*# ]] && continue
    key="${env_line%%=*}"
    val="${env_line#*=}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    if [[ "$val" =~ ^\".*\"$ ]] || [[ "$val" =~ ^\'.*\'$ ]]; then
      val="${val:1:-1}"
    fi
    if [[ -z "${!key:-}" ]]; then
      export "$key=$val"
    fi
  done < "$ENV_FILE"
fi

INPUT_FILE="${INPUT_FILE:-data/raw/kohsantepheap.jsonl}"
OUTPUT_FILE="${OUTPUT_FILE:-${INPUT_FILE}.translate_checkpoint.jsonl}"
OPENAI_MODEL="${OPENAI_MODEL:-gpt-4o-mini}"
MAX_RETRIES="${MAX_RETRIES:-5}"
SLEEP_BETWEEN="${SLEEP_BETWEEN:-0}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is not set." >&2
  exit 1
fi

if [[ ! -f "$INPUT_FILE" ]]; then
  echo "ERROR: input file not found: $INPUT_FILE" >&2
  exit 1
fi

for bin in curl jq; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $bin" >&2
    exit 1
  fi
done

mkdir -p "$(dirname "$OUTPUT_FILE")"
touch "$OUTPUT_FILE"

# Build set of URLs already translated (resume support).
DONE_LIST="$(mktemp)"
trap 'rm -f "$DONE_LIST"' EXIT
if [[ -s "$OUTPUT_FILE" ]]; then
  jq -r 'select(.url != null) | .url' "$OUTPUT_FILE" > "$DONE_LIST" 2>/dev/null || true
fi
DONE_COUNT=$(wc -l < "$DONE_LIST" | tr -d ' ')
TOTAL_COUNT=$(wc -l < "$INPUT_FILE" | tr -d ' ')
echo "Input: $INPUT_FILE ($TOTAL_COUNT records)"
echo "Output: $OUTPUT_FILE (already done: $DONE_COUNT)"
echo "Model: $OPENAI_MODEL"

# Call OpenAI to translate a single text. Echoes the translated text on stdout.
translate_text() {
  local text="$1"
  if [[ -z "$text" ]]; then
    echo ""
    return 0
  fi

  local payload
  payload=$(jq -n \
    --arg model "$OPENAI_MODEL" \
    --arg sys "You are a professional Khmer-to-English translator. Translate the user's text from Khmer to fluent, natural English. Preserve names, numbers, dates, and punctuation. Output ONLY the translated text with no preamble, no quotes, and no explanations." \
    --arg user "$text" \
    '{
      model: $model,
      temperature: 0,
      messages: [
        {role: "system", content: $sys},
        {role: "user",   content: $user}
      ]
    }')

  local attempt=0
  local resp http_code body
  while (( attempt < MAX_RETRIES )); do
    attempt=$((attempt + 1))
    resp=$(curl -sS -w $'\n%{http_code}' \
      https://api.openai.com/v1/chat/completions \
      -H "Authorization: Bearer ${OPENAI_API_KEY}" \
      -H "Content-Type: application/json" \
      --data-binary "$payload" || true)

    http_code=$(printf '%s' "$resp" | tail -n1)
    body=$(printf '%s' "$resp" | sed '$d')

    if [[ "$http_code" == "200" ]]; then
      printf '%s' "$body" | jq -r '.choices[0].message.content // ""'
      return 0
    fi

    echo "  WARN: HTTP $http_code (attempt $attempt/$MAX_RETRIES): $(printf '%s' "$body" | head -c 200)" >&2
    sleep $(( attempt * 2 ))
  done

  echo "ERROR: translation failed after $MAX_RETRIES retries" >&2
  return 1
}

PROCESSED=0
SKIPPED=0
line_no=0

while IFS= read -r line || [[ -n "$line" ]]; do
  line_no=$((line_no + 1))
  [[ -z "$line" ]] && continue

  url=$(printf '%s' "$line" | jq -r '.url // ""')
  if [[ -z "$url" ]]; then
    echo "[$line_no/$TOTAL_COUNT] skipping line without url" >&2
    continue
  fi

  if grep -Fxq -- "$url" "$DONE_LIST"; then
    SKIPPED=$((SKIPPED + 1))
    continue
  fi

  title=$(printf '%s' "$line" | jq -r '.title // ""')
  body=$(printf '%s' "$line" | jq -r '.body // ""')

  echo "[$line_no/$TOTAL_COUNT] translating: $url"

  if ! title_en=$(translate_text "$title"); then
    echo "ERROR: failed to translate title for $url; stopping." >&2
    exit 2
  fi
  if ! body_en=$(translate_text "$body"); then
    echo "ERROR: failed to translate body for $url; stopping." >&2
    exit 2
  fi

  printf '%s' "$line" | jq -c \
    --arg title_en "$title_en" \
    --arg body_en  "$body_en" \
    '. + {title_en: $title_en, body_en: $body_en}' >> "$OUTPUT_FILE"

  echo "$url" >> "$DONE_LIST"
  PROCESSED=$((PROCESSED + 1))

  if [[ "$SLEEP_BETWEEN" != "0" ]]; then
    sleep "$SLEEP_BETWEEN"
  fi
done < "$INPUT_FILE"

echo "Done. Translated $PROCESSED new records, skipped $SKIPPED already-done records."
echo "Output: $OUTPUT_FILE"
