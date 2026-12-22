#!/usr/bin/env bash
set -euo pipefail

# Prepare ~/ds1214 on rank 0 and distribute the runtime layout to ranks 1-3.
# Reuses the converted 1214 weights and Engram files of an existing sibling install
# (~/dsgb10) read-only, so no checkpoint download, conversion, or Engram repack is needed.
#
# Usage:
#   bash scripts/prepare-shared-1214.sh
#   DRY_RUN=1 bash scripts/prepare-shared-1214.sh
#   FLEET_SRC=/path/to/sibling/fleet.conf bash scripts/prepare-shared-1214.sh
#   SKIP_REMOTE=1 bash scripts/prepare-shared-1214.sh
#   API_KEY_SRC=$HOME/dsgb10-data/api-key bash scripts/prepare-shared-1214.sh
#
# Environment:
#   DATA_ROOT       recipe runtime root (default: ~/ds1214)
#   SHARED_ROOT     existing converted 1214 assets root (default: ~/dsgb10)
#   FLEET_SRC       existing fleet.conf to clone and rewrite (default: sibling checkout)
#   CFMLP_SRC       recipe cfmlp_1214_w1g.bin (default: this repository)
#   COPY_REPO_SEED_SRC  optional copy_repo_seed.bin to install on every rank
#   API_KEY_SRC     optional existing key file copied to API_KEY_DST (mode 600)
#   API_KEY_DST     default: ~/.ds1214_token
#   FORCE=1         replace conflicting non-symlink destinations
#   DRY_RUN=1       print actions without changing local or remote state
#   SKIP_REMOTE=1   configure rank 0 only

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
SIBLING_ROOT="$(cd -- "$REPO_ROOT/../DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark" 2>/dev/null && pwd || true)"

DATA_ROOT="${DATA_ROOT:-$HOME/ds1214}"
SHARED_ROOT="${SHARED_ROOT:-$HOME/dsgb10}"
FLEET_SRC="${FLEET_SRC:-${SIBLING_ROOT:+$SIBLING_ROOT/fleet.conf}}"
FLEET_DST="${FLEET_DST:-$DATA_ROOT/fleet.conf}"
CFMLP_SRC="${CFMLP_SRC:-$REPO_ROOT/cfmlp_1214_w1g.bin}"
COPY_REPO_SEED_SRC="${COPY_REPO_SEED_SRC:-}"
API_KEY_DST="${API_KEY_DST:-$HOME/.ds1214_token}"
API_KEY_SRC="${API_KEY_SRC:-}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_REMOTE="${SKIP_REMOTE:-0}"

say() { printf '%s\n' "$*"; }
warn() { printf 'prepare-shared-1214: WARN: %s\n' "$*" >&2; }
die() { printf 'prepare-shared-1214: ERROR: %s\n' "$*" >&2; exit 1; }

home_rel() {
  local p=$1
  if [ "$p" = "$HOME" ]; then
    printf '~\n'
  elif [[ "$p" == "$HOME/"* ]]; then
    printf '~/%s\n' "${p#"$HOME"/}"
  else
    printf '%s\n' "$p"
  fi
}

[ -n "$FLEET_SRC" ] && [ -r "$FLEET_SRC" ] || \
  die "FLEET_SRC not readable: ${FLEET_SRC:-<empty>} (set FLEET_SRC=/path/to/existing/fleet.conf)"
[ -r "$CFMLP_SRC" ] || die "missing $CFMLP_SRC"
[ -e "$SHARED_ROOT/weights/rank0.dsw" ] || die "missing $SHARED_ROOT/weights/rank0.dsw"
[ -e "$SHARED_ROOT/engram/engram-l1-r0of4.bin" ] || die "missing rank 0 Engram L1"
[ -e "$SHARED_ROOT/engram/engram-l14-r0of4.bin" ] || die "missing rank 0 Engram L14"
[ -e "$SHARED_ROOT/engram/engram_hashmap.bin" ] || die "missing $SHARED_ROOT/engram/engram_hashmap.bin"

TOKENIZER_SRC=""
for cand in \
  "$SHARED_ROOT/ckpt-1214/tokenizer.json" \
  "$SHARED_ROOT/ckpt-official/tokenizer.json" \
  "$SHARED_ROOT/tokenizer.json"; do
  if [ -e "$cand" ]; then
    TOKENIZER_SRC=$cand
    break
  fi
done
[ -n "$TOKENIZER_SRC" ] || die "missing tokenizer.json under $SHARED_ROOT"

SHARED_REL="$(home_rel "$SHARED_ROOT")"
DATA_REL="$(home_rel "$DATA_ROOT")"
[ "$SHARED_REL" != "$DATA_REL" ] || die "DATA_ROOT and SHARED_ROOT must be different"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# Clone the existing ring topology and rewrite only its model/runtime paths.
awk -v old="$SHARED_REL" -v new="$DATA_REL" '
  BEGIN { if (old == "") exit 2 }
  { line = $0; while ((i = index(line, old)) > 0) line = substr(line, 1, i - 1) new substr(line, i + length(old)); print line }
' "$FLEET_SRC" > "$tmp/fleet.conf"

if grep -qE '<USER>|<NODE' "$tmp/fleet.conf"; then
  die "FLEET_SRC contains template placeholders: $FLEET_SRC"
fi
if grep -qF "$SHARED_REL" "$tmp/fleet.conf"; then
  die "generated fleet still references $SHARED_REL"
fi
for r in 1 2 3; do
  grep -q "^RANK${r}_SSH=." "$tmp/fleet.conf" || die "FLEET_SRC has no RANK${r}_SSH"
done

fleet_value() {
  awk -F= -v key="$1" '$1 == key { sub(/^[^=]*=/, ""); print; exit }' "$tmp/fleet.conf"
}

mkdir_local() {
  if [ "$DRY_RUN" = 1 ]; then
    say "mkdir -p $*"
  else
    mkdir -p "$@"
  fi
}

link_file() {
  local src=$1 dst=$2
  [ -e "$src" ] || die "missing shared asset: $src"
  if [ "$DRY_RUN" = 1 ]; then
    say "ln -sfn $src $dst"
    return
  fi
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ] && [ ! -L "$dst" ]; then
    [ "$FORCE" = 1 ] || die "refusing to replace regular file $dst (set FORCE=1)"
    rm -f "$dst"
  fi
  ln -sfn "$src" "$dst"
}

copy_file() {
  local src=$1 dst=$2 mode=${3:-0644}
  [ -r "$src" ] || die "missing input file: $src"
  if [ "$DRY_RUN" = 1 ]; then
    say "install -m $mode $src $dst"
    return
  fi
  mkdir -p "$(dirname "$dst")"
  if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
    return
  fi
  install -m "$mode" "$src" "$dst"
}

say "Preparing rank 0: $DATA_ROOT (shared assets: $SHARED_ROOT)"
mkdir_local "$DATA_ROOT/bin" "$DATA_ROOT/engram" "$DATA_ROOT/engram-src" \
  "$DATA_ROOT/logs" "$DATA_ROOT/service" "$DATA_ROOT/spill" "$DATA_ROOT/weights"

link_file "$SHARED_ROOT/weights/rank0.dsw" "$DATA_ROOT/weights/rank0.dsw"
link_file "$SHARED_ROOT/engram/engram_hashmap.bin" "$DATA_ROOT/engram/engram_hashmap.bin"
link_file "$SHARED_ROOT/engram/engram-l1-r0of4.bin" "$DATA_ROOT/engram/engram-l1-r0of4.bin"
link_file "$SHARED_ROOT/engram/engram-l14-r0of4.bin" "$DATA_ROOT/engram/engram-l14-r0of4.bin"
if [ -e "$SHARED_ROOT/weights/RELEASE" ]; then
  link_file "$SHARED_ROOT/weights/RELEASE" "$DATA_ROOT/weights/RELEASE"
fi
if [ -e "$SHARED_ROOT/engram/RELEASE" ]; then
  link_file "$SHARED_ROOT/engram/RELEASE" "$DATA_ROOT/engram/RELEASE"
fi
link_file "$TOKENIZER_SRC" "$DATA_ROOT/tokenizer.json"
copy_file "$CFMLP_SRC" "$DATA_ROOT/cfmlp_1214_w1g.bin"
if [ -n "$COPY_REPO_SEED_SRC" ]; then
  copy_file "$COPY_REPO_SEED_SRC" "$DATA_ROOT/copy_repo_seed.bin"
fi

if [ "$DRY_RUN" = 1 ]; then
  say "install -m 0644 $tmp/fleet.conf $FLEET_DST"
  FLEET_EFFECTIVE="$tmp/fleet.conf"
else
  mkdir -p "$(dirname "$FLEET_DST")"
  if [ ! -f "$FLEET_DST" ] || ! cmp -s "$tmp/fleet.conf" "$FLEET_DST"; then
    install -m 0644 "$tmp/fleet.conf" "$FLEET_DST"
  fi
  FLEET_EFFECTIVE="$FLEET_DST"
fi

if [ -s "$API_KEY_DST" ]; then
  if [ "$DRY_RUN" != 1 ]; then
    perm=$(stat -c %a "$API_KEY_DST" 2>/dev/null || echo 600)
    [ $((8#$perm & 8#077)) = 0 ] || warn "$API_KEY_DST is readable by others; chmod 600 it"
  fi
elif [ -n "$API_KEY_SRC" ]; then
  copy_file "$API_KEY_SRC" "$API_KEY_DST" 0600
else
  warn "no API key at $API_KEY_DST; create it (chmod 600) or rerun with API_KEY_SRC=..."
fi

remote_prepare_script='
set -euo pipefail
rank=$1
shared_spec=$2
data_spec=$3
force=$4
expand_home() {
  case "$1" in
    "~") printf "%s\n" "$HOME" ;;
    "~/"*) printf "%s/%s\n" "$HOME" "${1#\~/}" ;;
    *) printf "%s\n" "$1" ;;
  esac
}
shared=$(expand_home "$shared_spec")
data=$(expand_home "$data_spec")
mkdir -p "$data/bin" "$data/engram" "$data/engram-src" "$data/logs" "$data/service" "$data/spill" "$data/weights"
link_file() {
  local src=$1 dst=$2
  [ -e "$src" ] || { echo "prepare-shared-1214: missing remote asset $src" >&2; exit 1; }
  if [ -e "$dst" ] && [ ! -L "$dst" ]; then
    [ "$force" = 1 ] || { echo "prepare-shared-1214: refusing to replace regular remote file $dst (set FORCE=1)" >&2; exit 1; }
    rm -f "$dst"
  fi
  ln -sfn "$src" "$dst"
}
link_file "$shared/weights/rank${rank}.dsw" "$data/weights/rank${rank}.dsw"
link_file "$shared/engram/engram_hashmap.bin" "$data/engram/engram_hashmap.bin"
link_file "$shared/engram/engram-l1-r${rank}of4.bin" "$data/engram/engram-l1-r${rank}of4.bin"
link_file "$shared/engram/engram-l14-r${rank}of4.bin" "$data/engram/engram-l14-r${rank}of4.bin"
if [ -e "$shared/weights/RELEASE" ]; then
  link_file "$shared/weights/RELEASE" "$data/weights/RELEASE"
fi
if [ -e "$shared/engram/RELEASE" ]; then
  link_file "$shared/engram/RELEASE" "$data/engram/RELEASE"
fi
'

remote_copy_path() {
  local rel=$1 name=$2
  if [[ "$rel" == "~/"* ]]; then
    printf '%s/%s\n' "${rel#\~/}" "$name"
  else
    printf '%s/%s\n' "$rel" "$name"
  fi
}

if [ "$SKIP_REMOTE" = 1 ]; then
  say "Skipping ranks 1-3 (SKIP_REMOTE=1)"
else
  command -v ssh >/dev/null 2>&1 || die "ssh not found"
  command -v scp >/dev/null 2>&1 || die "scp not found"
  for r in 1 2 3; do
    host="$(fleet_value "RANK${r}_SSH")"
    [ -n "$host" ] || die "empty RANK${r}_SSH in $FLEET_EFFECTIVE"
    say "Preparing rank $r on $host"
    if [ "$DRY_RUN" = 1 ]; then
      say "ssh $host bash -s -- $r $SHARED_REL $DATA_REL $FORCE"
      say "scp $CFMLP_SRC $host:$(remote_copy_path "$DATA_REL" cfmlp_1214_w1g.bin)"
      say "scp $FLEET_EFFECTIVE $host:$(remote_copy_path "$DATA_REL" fleet.conf)"
      if [ -n "$COPY_REPO_SEED_SRC" ]; then
        say "scp $COPY_REPO_SEED_SRC $host:$(remote_copy_path "$DATA_REL" copy_repo_seed.bin)"
      fi
    else
      ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" \
        bash -s -- "$r" "$SHARED_REL" "$DATA_REL" "$FORCE" <<< "$remote_prepare_script"
      scp -q -o BatchMode=yes -o ConnectTimeout=10 "$CFMLP_SRC" \
        "$host:$(remote_copy_path "$DATA_REL" cfmlp_1214_w1g.bin)"
      scp -q -o BatchMode=yes -o ConnectTimeout=10 "$FLEET_EFFECTIVE" \
        "$host:$(remote_copy_path "$DATA_REL" fleet.conf)"
      if [ -n "$COPY_REPO_SEED_SRC" ]; then
        scp -q -o BatchMode=yes -o ConnectTimeout=10 "$COPY_REPO_SEED_SRC" \
          "$host:$(remote_copy_path "$DATA_REL" copy_repo_seed.bin)"
      fi
    fi
  done
fi

say ""
say "Prepared shared 1214 layout under $DATA_REL (rank 0: $DATA_ROOT)."
say "Rank weights/Engram stay read-only under $SHARED_REL; recipe spill and service state stay under $DATA_ROOT."
if [ ! -x "$DATA_ROOT/bin/dsgb10_rank" ] || [ ! -x "$DATA_ROOT/bin/dsfront" ]; then
  say "Next: build the patched engine/frontend and install binaries in $DATA_ROOT/bin/ (README Quick Start)."
fi
say "Next: stop the sibling service before starting this recipe (both stacks share the same four ranks), then:"
say "  bash $REPO_ROOT/scripts/start-1214-w5.sh start"
