#!/usr/bin/env bash
# One member of a split formation: stages the layer package on local disk, then serves
# its share of the model. The coordinator measures once every stage has joined.
#
# Inputs (environment, set by split.py):
#   JIANYANG_ROLE              coordinator | joiner
#   JIANYANG_LEADER_HOST       the coordinator's LAN address (formation rendezvous)
#   SPLIT_REPO / SPLIT_REV     the layer package on Hugging Face, or
#   SPLIT_GGUF / _SHA256       a single GGUF already on every member, relative to $HOME
#   SPLIT_GGUF_URL             where to download SPLIT_GGUF from when a member lacks a verified copy
#   SPLIT_STAGES               how many machines the split must span before measuring
#   SPLIT_ARM                  off | default | ngram | dflash | mtp (speculation for this formation)
#   SPLIT_WORKLOADS            comma list of chat (spec-prompts) and agent (coding-agent transcripts);
#                              default chat. Agent turns need SPLIT_CTX of 65536.
#   SPLIT_DRAFT_URL / _SHA256  the DFlash draft the dflash arm serves explicitly; every member
#                              holds it at the same path, since the final stage loads it
#   SPLIT_DFLASH_CAP           draft tokens per block for the dflash arm, empty for the default
#   SPLIT_DFLASH_FIXED         1 to pin blocks at the cap (adaptive sizing off), for profiling
#   SPLIT_LIMIT                measure only this many prompts, for profiling
#   SPLIT_WIRE_MBPS            simulated per-hop bandwidth limit, empty for none
#   SPLIT_LOCK                 JSON list of {"node","layer_start","layer_end"} pinning every stage; the
#                              planner otherwise uses the fewest nodes that fit
#   SPLIT_PREFIX               1 to measure prefix-cache reuse on agent turns instead of decode speed
#   SPLIT_CODEC                activation wire codec for every arm (skippy.activation_codec), empty for the default
#   SPLIT_WIRE_DELAY_MS        injected per-hop delay, 0 for the plain LAN
#   SPLIT_LANES / SPLIT_CTX    parallel lanes and context per lane
#   SPLIT_ALLOW_UNCERTIFIED    1 to serve an architecture CI has not certified for splits
#   SPLIT_JOIN_TOKEN           joiner only: the mesh invite, handed over by whoever submitted the
#                              jobs, for members on different LANs that cannot reach each other's
#                              console. The joiner then serves until its mesh has no peers left.
#   SPLIT_PUBLISH_INVITE       coordinator only: 1 to print the invite as SPLIT_INVITE for that hand-over
#   SPLIT_MAX_VRAM             cap this member's advertised memory (GB). The mesh makes the member
#                              with the most memory stage 0, so capping the others puts stage 0
#                              (and the client) where the coordinator runs.
#   SPLIT_CUT                  layer boundaries for an even cut, e.g. "32" or "16,32,48"
set -uo pipefail

cd mesh-llm
HERE="$PWD/bench/glm-wan"
ART="${JIANYANG_ARTIFACT_DIR:?}"
ROLE="${JIANYANG_ROLE:?}"
API=9447
CONSOLE=3232

TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/mesh-llm-target}"
BIN=""
for candidate in "$TARGET_DIR/release/mesh-llm" target/release/mesh-llm; do
  [ -x "$candidate" ] && { BIN="$candidate"; break; }
done
[ -n "$BIN" ] || { echo "no release host build" >&2; exit 1; }
export MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR="$PWD/target/release/native-runtimes"
export MESH_LLM_NATIVE_RUNTIME_CACHE_DIR="$HOME/.cache/glm-wan-native-runtime-cache"

# Every member serves from its own verified copy in a private Hugging Face cache. The
# shared model store returns I/O errors on writes this large, so the coordinator downloads
# the package once (or already holds it) and the joiners copy it from the coordinator.
export HF_HOME="$HOME/.cache/split-bench-hf"
export HF_HUB_OFFLINE=1
REPO_DIR="models--${SPLIT_REPO//\//--}"
LOCAL="$HF_HOME/hub/$REPO_DIR/snapshots/$SPLIT_REV"
# A real Hugging Face cache has blobs/ beside snapshots/, and the resolver requires it.
mkdir -p "$LOCAL" "$HF_HOME/hub/$REPO_DIR/blobs"
PKG_PORT=9446
LEAD="${JIANYANG_LEADER_HOST:-}"

# Fetch every file the manifest names from BASE (Hugging Face, or the coordinator on the
# LAN), then check each against the manifest's SHA-256 before trusting the copy.
fetch_package() {
  local base="$1"
  curl -fsSL --retry 5 -o "$LOCAL/model-package.json" "$base/model-package.json" || return 1
  # A file already here with the manifest's SHA-256 is kept; anything else is fetched
  # whole, since the coordinator's server cannot resume a partial file.
  python3 -c 'import json,sys; [print(e["path"], e["sha256"]) for e in json.load(open(sys.argv[1]))["artifact_catalog"]["entries"]]' \
    "$LOCAL/model-package.json" | while read -r path sha; do
    mkdir -p "$LOCAL/$(dirname "$path")"
    if [ -f "$LOCAL/$path" ] && [ "$( (sha256sum "$LOCAL/$path" 2>/dev/null || shasum -a 256 "$LOCAL/$path") | cut -d' ' -f1)" = "$sha" ]; then
      continue
    fi
    rm -f "$LOCAL/$path"
    curl -fsSL --retry 10 -o "$LOCAL/$path" "$base/$path" || { echo "fetch failed: $path" >&2; exit 1; }
  done || return 1
  SNAP="$LOCAL" python3 - <<'PY' || { echo "staged package failed verification" >&2; return 1; }
import hashlib, json, os, sys
snap = os.environ["SNAP"]
bad = []
for entry in json.load(open(os.path.join(snap, "model-package.json")))["artifact_catalog"]["entries"]:
    h = hashlib.sha256()
    try:
        with open(os.path.join(snap, entry["path"]), "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
    except OSError:
        bad.append(entry["path"]); continue
    if h.hexdigest() != entry["sha256"]:
        bad.append(entry["path"])
if bad:
    print("bad files:", bad); sys.exit(1)
PY
  # The resolver reads a Hugging Face cache: snapshot entries are links to blobs/<sha256>.
  SNAP="$LOCAL" python3 - <<'PY' || return 1
import json, os
snap = os.environ["SNAP"]
blobs = os.path.join(os.path.dirname(os.path.dirname(snap)), "blobs")
for entry in json.load(open(os.path.join(snap, "model-package.json")))["artifact_catalog"]["entries"]:
    path = os.path.join(snap, entry["path"])
    if os.path.islink(path):
        continue
    blob = os.path.join(blobs, entry["sha256"])
    os.replace(path, blob)
    os.symlink(os.path.relpath(blob, os.path.dirname(path)), path)
PY
  touch "$LOCAL/.verified"
}

# GLM-5.3-Flash's package (manifest 1341078e) is not on Hugging Face as served; a node
# without a verified copy rebuilds it from the published layers.
if [ -z "${SPLIT_GGUF:-}" ] && [ "${SPLIT_REV:-}" = 1341078ef859d8ddf5cad491c619c463491fac82 ] && [ ! -f "$LOCAL/.verified" ]; then
  echo "GLM package not staged here; running glm/stage.sh"
  bash "$HERE/glm/stage.sh" || { echo "GLM staging failed" >&2; exit 1; }
fi
# SPLIT_GGUF_REPO / _REV / _SHARDS ("path@sha256,path@sha256,..."): a multi-file upstream GGUF that
# every member downloads into a pinned HF snapshot and checks shard by shard. SPLIT_GGUF is then
# the first shard, relative to $HOME, and llama.cpp loads the rest beside it.
if [ -n "${SPLIT_GGUF_SHARDS:-}" ]; then
  GHUB="$HF_HOME/hub/models--${SPLIT_GGUF_REPO//\//--}"
  GSNAP="$GHUB/snapshots/${SPLIT_GGUF_REV:?}"
  mkdir -p "$GHUB/blobs" "$GHUB/refs"
  if [ ! -f "$GSNAP/.verified" ]; then
    T0=$(date +%s)
    while IFS=@ read -r gpath gsha; do
      [ -n "$gpath" ] || continue
      (
        blob="$GHUB/blobs/$gsha"; link="$GSNAP/$gpath"; mkdir -p "$(dirname "$link")"
        for _ in 1 2 3; do
          [ -f "$blob" ] && [ "$(sha256sum "$blob" | cut -d' ' -f1)" = "$gsha" ] && break
          rm -f "$blob"; curl -fsSL --retry 10 -o "$blob" "https://huggingface.co/$SPLIT_GGUF_REPO/resolve/$SPLIT_GGUF_REV/$gpath"
        done
        [ "$(sha256sum "$blob" | cut -d' ' -f1)" = "$gsha" ] || { echo "shard $gpath failed verification" >&2; exit 1; }
        ln -sf "$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], os.path.dirname(sys.argv[2])))' "$blob" "$link")" "$link"
        echo "shard verified: $gpath"
      ) &
    done <<< "$(echo "$SPLIT_GGUF_SHARDS" | tr ',' '\n')"
    wait
    ok=1; for s in $(echo "$SPLIT_GGUF_SHARDS" | tr ',' '\n' | cut -d@ -f1); do [ -e "$GSNAP/$s" ] || ok=0; done
    [ "$ok" = 1 ] || { echo "GGUF shards incomplete" >&2; exit 1; }
    printf '%s' "$SPLIT_GGUF_REV" > "$GHUB/refs/main"; touch "$GSNAP/.verified"
    echo "GGUF shards staged and verified in $(( $(date +%s) - T0 ))s"
  fi
fi
# SPLIT_REQUANT=<type>: serve a local variant of the staged GGUF with dense Q8_0 tensors
# requantized to <type> (requant.sh), built on this node and checked against the peer's hashes.
if [ -n "${SPLIT_REQUANT:-}" ] && [ -n "${SPLIT_GGUF:-}" ]; then
  RQ_OUT="$HOME/.cache/glm-requant/out-${SPLIT_GGUF_REV:-local}-$SPLIT_REQUANT"
  RQ_LOG="$ART/requant.log"
  bash "$HERE/requant.sh" "$HOME/$SPLIT_GGUF" "$RQ_OUT" "$SPLIT_REQUANT" | tee "$RQ_LOG" || { echo "requant failed" >&2; exit 1; }
  RQ_FIRST=$(sed -n 's/^REQUANT_FIRST //p' "$RQ_LOG")
  SPLIT_GGUF="${RQ_FIRST#$HOME/}"
  SPLIT_GGUF_SHA256=$(sha256sum "$RQ_FIRST" | cut -d' ' -f1)
  echo "serving requantized variant $SPLIT_GGUF"
fi
if [ -n "${SPLIT_GGUF:-}" ]; then
  # A whole GGUF each member already holds: check it, and skip package staging.
  MODEL_FILE="$HOME/$SPLIT_GGUF"
  gguf_ok() { [ -f "$MODEL_FILE" ] && echo "${SPLIT_GGUF_SHA256:?}  $MODEL_FILE" | sha256sum -c --quiet; }
  if ! gguf_ok && [ -n "${SPLIT_GGUF_URL:-}" ]; then
    # A member without the GGUF (another site has no shared model store) downloads
    # its own copy to local disk from the pinned revision.
    mkdir -p "$(dirname "$MODEL_FILE")"
    for _ in 1 2 3; do
      T0=$(date +%s)
      rm -f "$MODEL_FILE.part"
      curl -fsSL --retry 10 -o "$MODEL_FILE.part" "$SPLIT_GGUF_URL" && mv "$MODEL_FILE.part" "$MODEL_FILE"
      gguf_ok && { echo "downloaded $SPLIT_GGUF in $(( $(date +%s) - T0 ))s"; break; }
    done
  fi
  gguf_ok || { echo "$MODEL_FILE failed verification" >&2; exit 1; }
  echo "serving the verified GGUF $MODEL_FILE"
elif [ ! -f "$LOCAL/.verified" ]; then
  T0=$(date +%s)
  if [ "$ROLE" = joiner ] && [ -n "$LEAD" ]; then
    # The coordinator holds a verified copy and serves it on the LAN; one internet download
    # per package instead of one per machine.
    for _ in $(seq 1 360); do
      curl -sf -m 5 -o /dev/null "http://$LEAD:$PKG_PORT/.verified" && break
      sleep 10
    done
    echo "copying $SPLIT_REPO@${SPLIT_REV:0:9} from the coordinator at $LEAD"
    fetch_package "http://$LEAD:$PKG_PORT" || exit 1
  else
    echo "downloading $SPLIT_REPO@${SPLIT_REV:0:9} from Hugging Face"
    fetch_package "https://huggingface.co/$SPLIT_REPO/resolve/$SPLIT_REV" || exit 1
  fi
  echo "package staged and verified in $(( $(date +%s) - T0 ))s"
fi
if [ "$ROLE" = coordinator ] && [ -z "${SPLIT_GGUF:-}" ]; then
  python3 -m http.server "$PKG_PORT" --directory "$LOCAL" >"$ART/package-server.log" 2>&1 &
  PKG_SERVER=$!
fi

# Staging leaves the model in the page cache. On GB10's unified memory CUDA can fail to
# initialise against it, so drop the cached pages of the model files before serving.
python3 - "$HF_HOME/hub" <<'PY' || true
import os, sys
dropped = 0
for root, _, files in os.walk(sys.argv[1]):
    if "/blobs" not in root:
        continue
    for name in files:
        try:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); dropped += 1
        except OSError:
            pass
print(f"dropped page cache for {dropped} model files")
PY
if [ "${SPLIT_ARM:?}" = dflash ]; then
  # main needs an explicit draft for a remote final stage to sit in a pinned Hugging Face
  # snapshot, so every member installs it as HF_HOME/hub/models--org--repo/snapshots/rev/file.
  DRAFT_REPO=$(printf '%s' "$SPLIT_DRAFT_URL" | sed -E 's#https://huggingface.co/([^/]+)/([^/]+)/resolve/.*#\1--\2#')
  DRAFT_REV=$(printf '%s' "$SPLIT_DRAFT_URL" | sed -E 's#.*/resolve/([^/]+)/.*#\1#')
  DRAFT_HUB="$HF_HOME/hub/models--$DRAFT_REPO"
  DRAFT="$DRAFT_HUB/snapshots/$DRAFT_REV/${SPLIT_DRAFT_URL##*/}"
  mkdir -p "$(dirname "$DRAFT")" "$DRAFT_HUB/blobs" "$DRAFT_HUB/refs"
  OLD_DRAFT="$HOME/.cache/dflash-bench-models/${SPLIT_DRAFT_URL##*/}"
  if [ ! -e "$DRAFT" ] && [ -f "$OLD_DRAFT" ]; then
    cp "$OLD_DRAFT" "$DRAFT_HUB/blobs/$SPLIT_DRAFT_SHA256" && ln -sf "../../blobs/$SPLIT_DRAFT_SHA256" "$DRAFT"
  fi
  draft_ok() { [ "$( (sha256sum "$DRAFT" 2>/dev/null || shasum -a 256 "$DRAFT") | cut -d' ' -f1)" = "${SPLIT_DRAFT_SHA256:?}" ]; }
  for _ in 1 2 3; do
    draft_ok && break
    rm -f "$DRAFT" "$DRAFT_HUB/blobs/$SPLIT_DRAFT_SHA256"
    curl -fsSL --retry 10 -o "$DRAFT_HUB/blobs/$SPLIT_DRAFT_SHA256" "${SPLIT_DRAFT_URL:?}" \
      && ln -sf "../../blobs/$SPLIT_DRAFT_SHA256" "$DRAFT" || true
  done
  draft_ok || { echo "draft $DRAFT failed verification" >&2; exit 1; }
  printf '%s' "$DRAFT_REV" > "$DRAFT_HUB/refs/main"
  echo "draft verified: $DRAFT"
  DFLASH_TOML="$ART/split-dflash.toml"
  printf '[defaults.speculative]\nstrategy = "dflash"\ndraft_model_path = "%s"\n' "$DRAFT" > "$DFLASH_TOML"
  [ -n "${SPLIT_DFLASH_CAP:-}" ] && printf 'draft_max_tokens = %s\n' "$SPLIT_DFLASH_CAP" >> "$DFLASH_TOML"
fi

# One config file carries both the codec and the dflash arm's draft, since a serve takes one.
ARM_CONFIG="$ART/split-arm.toml"
: > "$ARM_CONFIG"
if [ -n "${SPLIT_CODEC:-}" ]; then
  printf '[defaults.skippy]\nactivation_codec = "%s"\n' "$SPLIT_CODEC" >> "$ARM_CONFIG"
fi
[ -n "${DFLASH_TOML:-}" ] && cat "$DFLASH_TOML" >> "$ARM_CONFIG"

case "${SPLIT_ARM:?}" in
  off) ARM_FLAGS="--speculative-strategy disabled" ;;
  default) ARM_FLAGS="" ;;
  ngram) ARM_FLAGS="--speculative-strategy ngram-suffix" ;;
  # Every member gets the config: the mesh, not jy, elects which node plans the split.
  dflash) ARM_FLAGS="" ;;
  mtp) ARM_FLAGS="--speculative-strategy mtp" ;;
  *) echo "unknown arm $SPLIT_ARM" >&2; exit 1 ;;
esac
[ -s "$ARM_CONFIG" ] && ARM_FLAGS="$ARM_FLAGS --config $ARM_CONFIG"
export MESH_LLM_BENCH_DOWNSTREAM_WIRE_DELAY_MS="${SPLIT_WIRE_DELAY_MS:-0}"
[ -n "${SPLIT_WIRE_MBPS:-}" ] && export MESH_LLM_BENCH_DOWNSTREAM_WIRE_MBPS="$SPLIT_WIRE_MBPS"
[ "${SPLIT_DFLASH_FIXED:-0}" = 1 ] && export SKIPPY_DFLASH_ADAPTIVE=0
# Capacity-only placement packs a model that fits one node onto that node (63 of 64
# layers), which measures a split that barely exists. An explicit cut levels the
# stages; --auto-balance is what honours it, and its re-cut loop has nothing to fix on
# identical machines. The layout is logged before and after measuring to show if it did.
if [ -n "${SPLIT_CUT:-}" ]; then
  export MESH_LLM_AUTO_BALANCE_INITIAL_CUT="$SPLIT_CUT"
  BALANCE_FLAGS="--auto-balance"
fi
MODEL="${MODEL_FILE:-$SPLIT_REPO@$SPLIT_REV}"
SPLIT_FLAGS="--split ${BALANCE_FLAGS:-}"
if [ -n "${SPLIT_LOCK:-}" ]; then
  # Every member gets the same lock; it names the package by ref and manifest digest.
  LOCK_FILE="$ART/split-topology-lock.json"
  MANIFEST_SHA=$( (sha256sum "$LOCAL/model-package.json" 2>/dev/null || shasum -a 256 "$LOCAL/model-package.json") | cut -d' ' -f1)
  MODEL_REF="$SPLIT_REPO@$SPLIT_REV" LOCK="$SPLIT_LOCK" SHA="$MANIFEST_SHA" python3 -c '
import json, os
print(json.dumps({"version": 1, "model": os.environ["MODEL_REF"], "manifest_sha256": os.environ["SHA"],
                  "stages": json.loads(os.environ["LOCK"])}))' > "$LOCK_FILE"
  SPLIT_FLAGS="--split --split-topology-lock $LOCK_FILE"
fi
# main removed --allow-uncertified-split; SPLIT_ALLOW_UNCERTIFIED is ignored.
LOG="$ART/$ROLE.log"
# SPLIT_NSYS=1 runs this stage under Nsight Systems and captures a 120 s window of decode.
NSYS=""; NSYS_BIN=$(command -v nsys || ls /usr/local/cuda/bin/nsys 2>/dev/null || true)
if [ "${SPLIT_NSYS:-0}" = 1 ] && [ -n "$NSYS_BIN" ]; then
  NSYS_SESSION="glm-$ROLE-$$"
  NSYS="$NSYS_BIN launch --session-new=$NSYS_SESSION --trace=cuda,nvtx,osrt --cuda-graph-trace=node"
  echo "profiling this stage with $NSYS_BIN"
fi
nsys_window() {  # nsys_window <delay_s> <duration_s>
  [ -n "$NSYS" ] || return 0
  ( sleep "$1"
    "$NSYS_BIN" start --session="$NSYS_SESSION" --output="$ART/nsys-$ROLE" --force-overwrite=true && echo "nsys capture started"
    sleep "$2"
    "$NSYS_BIN" stop --session="$NSYS_SESSION" && echo "nsys capture stopped"
    "$NSYS_BIN" stats --force-export=true --report cuda_gpu_kern_sum --report cuda_api_sum --report cuda_kern_exec_sum \
      --format csv --output "$ART/nsys-$ROLE" "$ART/nsys-$ROLE.nsys-rep" >/dev/null 2>&1 && echo "nsys stats written"
    python3 - "$ART" "$ROLE" "$2" <<'PY' || true
import csv, glob, json, sys
art, role, dur = sys.argv[1], sys.argv[2], float(sys.argv[3])
out = {"role": role, "window_s": dur}
for path in glob.glob(f"{art}/nsys-{role}_cuda_gpu_kern_sum*.csv"):
    rows = list(csv.DictReader(open(path)))
    total = sum(float(r.get("Total Time (ns)", 0)) for r in rows)
    out["kernel_busy_fraction"] = total / (dur * 1e9)
    out["kernel_instances"] = sum(int(r.get("Instances", 0)) for r in rows)
    out["top_kernels"] = [(r["Name"][:80], round(float(r["Time (%)"]), 1), int(r["Instances"])) for r in rows[:12]]
for path in glob.glob(f"{art}/nsys-{role}_cuda_api_sum*.csv"):
    rows = list(csv.DictReader(open(path)))
    out["top_api"] = [(r["Name"], round(float(r["Time (%)"]), 1), int(r["Num Calls"])) for r in rows[:8]]
print("NSYS_SUMMARY " + json.dumps(out))
PY
  ) &
}
# A fixed iroh identity, so the submitter can build this node's invite in advance and a
# member at another site can join without reading it from this node's console.
if [ -n "${SPLIT_NODE_KEY:-}" ]; then
  KEY_DIR="$(mktemp -d)"; chmod 700 "$KEY_DIR"
  ( umask 077; printf '%s' "$SPLIT_NODE_KEY" > "$KEY_DIR/key" )
  export MESH_LLM_NODE_KEY_PATH="$KEY_DIR/key"
  echo "using the submitted node key"
fi

VRAM_FLAGS=""
[ -n "${SPLIT_MAX_VRAM:-}" ] && VRAM_FLAGS="--max-vram $SPLIT_MAX_VRAM"

if [ "$ROLE" = joiner ] && [ -n "${SPLIT_JOIN_TOKEN:-}" ]; then
  echo "joining the mesh with the handed-over invite"
  # The invite names the coordinator's node key, which outlives its runs, so the joiner may
  # be submitted with a previous run's invite and start before the coordinator is up. Retry
  # the join until it has a peer, for up to an hour.
  join() {
    if [ -n "$NSYS" ]; then
      NSYS_SESSION="glm-$ROLE-$$-$(date +%s)"
      NSYS="$NSYS_BIN launch --session-new=$NSYS_SESSION --trace=cuda,nvtx,osrt --cuda-graph-trace=node"
    fi
    $NSYS "$BIN" --log-format json --parallel "${SPLIT_LANES:-1}" $VRAM_FLAGS $ARM_FLAGS serve --model "$MODEL" $SPLIT_FLAGS \
      --join "$SPLIT_JOIN_TOKEN" --ctx-size "${SPLIT_CTX:-8192}" --port "$API" --console "$CONSOLE" --bind-port 7843 \
      >>"$LOG" 2>&1 &
    SERVE=$!; T_START=$(date +%s)
  }
  join
  trap 'grep -E "\"level\":\"error\"" "$LOG" | tail -5 >&2; tail -60 "$LOG" >&2; kill "$SERVE" 2>/dev/null || true' EXIT
  # The coordinator is on another LAN, so watch this node's own view of the mesh: once
  # it has had a peer, serve until it has had none for two minutes.
  SEEN=0; MISSES=0; T_JOIN=$(date +%s)
  while true; do
    if ! kill -0 "$SERVE" 2>/dev/null; then
      [ "$SEEN" = 1 ] && break
      [ $(( $(date +%s) - T_JOIN )) -gt ${SPLIT_PEER_WAIT_S:-3600} ] && { echo "no coordinator within an hour" >&2; exit 1; }
      echo "join ended before the mesh formed; retrying in 20s"; sleep 20; join; continue
    fi
    if [ "$SEEN" = 0 ] && [ $(( $(date +%s) - T_JOIN )) -gt ${SPLIT_PEER_WAIT_S:-3600} ]; then echo "no peer within an hour" >&2; exit 1; fi
    # A join that has found no peer in two minutes may be serving alone; start it again.
    if [ "$SEEN" = 0 ] && [ $(( $(date +%s) - T_START )) -gt 120 ]; then
      echo "no peer yet; restarting the join"; kill "$SERVE" 2>/dev/null; wait "$SERVE" 2>/dev/null; sleep 20; join; continue
    fi
    grep -qE 'model launch failed|Failed to start model' "$LOG" && { echo "the model failed to launch on this joiner" >&2; exit 1; }
    PEERS=$(curl -sf -m 5 "http://127.0.0.1:$CONSOLE/api/status" 2>/dev/null \
      | python3 -c 'import json,sys; print(len(json.load(sys.stdin).get("peers") or []))' 2>/dev/null || echo 0)
    if [ "$PEERS" -gt 0 ]; then
      [ "$SEEN" = 0 ] && { echo "joined: $PEERS peer(s)"; curl -sf -m 10 "http://127.0.0.1:$CONSOLE/api/diagnostics/network" > "$ART/network-joiner.json" 2>/dev/null || true; }
      [ "$SEEN" = 0 ] && nsys_window 300 120
      SEEN=1; MISSES=0
    elif [ "$SEEN" = 1 ]; then
      MISSES=$((MISSES + 1)); [ "$MISSES" -ge 12 ] && break
    fi
    sleep 10
  done
  curl -sf -m 10 "http://127.0.0.1:$CONSOLE/api/diagnostics/network" > "$ART/network-joiner-end.json" 2>/dev/null || true
  echo "joiner finished"
  exit 0
fi

if [ "$ROLE" = joiner ]; then
  LEAD="${JIANYANG_LEADER_HOST:?no leader host in the formation env}"
  TOKEN=""
  for _ in $(seq 1 360); do
    TOKEN=$(curl -sf -m 5 "http://$LEAD:$CONSOLE/api/status" 2>/dev/null \
      | python3 -c 'import json,sys; print(json.load(sys.stdin).get("token",""))' 2>/dev/null || true)
    [ -n "$TOKEN" ] && break
    sleep 5
  done
  [ -n "$TOKEN" ] || { echo "no invite token from $LEAD after 30m" >&2; exit 1; }
  echo "joining the mesh at $LEAD"
  $NSYS "$BIN" --log-format json --parallel "${SPLIT_LANES:-1}" $VRAM_FLAGS $ARM_FLAGS serve --model "$MODEL" $SPLIT_FLAGS \
    --join "$TOKEN" --ctx-size "${SPLIT_CTX:-8192}" --port "$API" --console "$CONSOLE" --bind-port 7843 \
    >"$LOG" 2>&1 &
  SERVE=$!
  trap 'grep -E "\"level\":\"error\"" "$LOG" | tail -5 >&2; tail -60 "$LOG" >&2; kill "$SERVE" 2>/dev/null || true' EXIT
  # Serve until the coordinator goes away: it owns the measurement and the end of the run.
  MISSES=0
  while kill -0 "$SERVE" 2>/dev/null; do
    # The mesh may elect this joiner to plan the split; if its launch fails the
    # coordinator only stands by, so the failure has to end the formation here.
    grep -qE 'model launch failed|Failed to start model' "$LOG" && { echo "the model failed to launch on this joiner" >&2; exit 1; }
    if curl -sf -m 5 "http://$LEAD:$CONSOLE/api/status" >/dev/null 2>&1; then MISSES=0
    else MISSES=$((MISSES + 1)); [ "$MISSES" -ge 6 ] && break; fi
    sleep 10
  done
  echo "joiner finished"
  exit 0
fi

$NSYS "$BIN" --log-format json --parallel "${SPLIT_LANES:-1}" $VRAM_FLAGS $ARM_FLAGS serve --model "$MODEL" $SPLIT_FLAGS --listen-all \
  --ctx-size "${SPLIT_CTX:-8192}" --port "$API" --console "$CONSOLE" --bind-port 7842 >"$LOG" 2>&1 &
SERVE=$!
# Only kill what was started: `kill 0` would signal this whole process group, the
# script included, and turn a finished run into a failed job.
trap 'rc=$?; [ $rc -ne 0 ] && tail -120 "$LOG" >&2; kill "$SERVE" ${PKG_SERVER:+"$PKG_SERVER"} 2>/dev/null || true' EXIT

if [ "${SPLIT_PUBLISH_INVITE:-0}" = 1 ]; then
  for _ in $(seq 1 120); do
    INVITE=$(curl -sf -m 5 "http://127.0.0.1:$CONSOLE/api/status" 2>/dev/null \
      | python3 -c 'import json,sys; print(json.load(sys.stdin).get("token",""))' 2>/dev/null || true)
    [ -n "$INVITE" ] && { echo "SPLIT_INVITE $INVITE"; break; }
    kill -0 "$SERVE" 2>/dev/null || break
    sleep 5
  done
fi

MODEL_ID=""
# Joiners copy the package from this node first; a first copy of a ~190 GB package to
# several joiners at once takes over an hour, so wait up to three hours for the stages.
for i in $(seq 1 $(( ${SPLIT_PEER_WAIT_S:-10800} / 10 ))); do
  MODEL_ID=$(curl -sf -m 5 "http://127.0.0.1:$CONSOLE/api/status" 2>/dev/null | STAGES="$SPLIT_STAGES" python3 -c '
import json, os, sys
d = json.load(sys.stdin); st = (d.get("runtime") or {}).get("stages") or []
name = d.get("model_name") or (st[0].get("model_id") if st else "") or ""
# On identical machines the mesh elects the node with the smallest ID to run the split, which
# may be a joiner; this node then routes requests to it. Ready means every stage is ready.
ready = len(st) >= int(os.environ["STAGES"]) and all(s.get("state") == "ready" for s in st)
print(name if ready and (d.get("llama_ready") or d.get("serving_models")) else "")' 2>/dev/null || true)
  [ -n "$MODEL_ID" ] && break
  [ $((i % 6)) -eq 0 ] && echo "waiting for $SPLIT_STAGES stages — $((i * 10))s"
  kill -0 "$SERVE" 2>/dev/null || { echo "coordinator died while forming" >&2; exit 1; }
  # A failed launch leaves the node up in standby, so the wait would only time out.
  grep -qE 'model launch failed|Failed to start model' "$LOG" && { echo "the model failed to launch" >&2; exit 1; }
  sleep 10
done
[ -n "$MODEL_ID" ] || { echo "the split never reached $SPLIT_STAGES stages in 3 hours" >&2; exit 1; }
SPANS=$(curl -sf -m 5 "http://127.0.0.1:$CONSOLE/api/status" | python3 -c '
import json, sys
st = (json.load(sys.stdin).get("runtime") or {}).get("stages") or []
print(" ".join("%s-%s" % (s.get("layer_start"), s.get("layer_end")) for s in sorted(st, key=lambda s: s["stage_index"])))' 2>/dev/null || true)
echo "split serving $MODEL_ID across $SPLIT_STAGES stages: layers $SPANS"
if [ "$SPLIT_ARM" != off ] && grep -qE 'serving without speculation|DFlash unavailable' "$LOG"; then
  grep -E 'serving without speculation|DFlash unavailable' "$LOG" | tail -2 | cut -c1-600 >&2
  echo "speculation is off for the $SPLIT_ARM arm; refusing to measure" >&2; exit 1
fi
nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw,pstate --format=csv,noheader | sed "s/^/gpu: $SPLIT_ARM /" || true

# The path iroh picked to every peer (direct or relay, with RTT), so a WAN result says
# what it ran over.
net_paths() {
  curl -sf -m 10 "http://127.0.0.1:$CONSOLE/api/diagnostics/network" > "$ART/network-$1.json" 2>/dev/null || true
  python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
peers = [{"peer": p.get("short_node_id"), "path": p.get("path"), "rtt_ms": p.get("rtt_ms")} for p in d.get("peers") or []]
adv = d.get("advertisement") or {}
print("SPLIT_NET " + json.dumps({"when": sys.argv[2], "peers": peers, "verdict": adv.get("verdict"),
      "public_candidates": [c.get("addr") for c in adv.get("public_candidates") or []]}))' "$ART/network-$1.json" "$1" 2>/dev/null \
    || echo "SPLIT_NET {\"when\": \"$1\", \"error\": \"no diagnostics\"}"
}
net_paths before
# iroh's RTT to each peer moves during a run on a real WAN, so sample it every 30s.
( while kill -0 "$SERVE" 2>/dev/null; do
    curl -sf -m 5 "http://127.0.0.1:$CONSOLE/api/diagnostics/network" 2>/dev/null \
      | python3 -c 'import json,sys,time; d=json.load(sys.stdin); print(int(time.time()), " ".join("%s:%s:%s" % (p.get("short_node_id"), p.get("path"), p.get("rtt_ms")) for p in d.get("peers") or []))' \
      >> "$ART/rtt-samples.txt" 2>/dev/null
    sleep 30
  done ) &
RTT_SAMPLER=$!
ARM_LABEL="$SPLIT_ARM${SPLIT_DFLASH_CAP:+-k$SPLIT_DFLASH_CAP}"
if [ "${SPLIT_PREFIX:-0}" = 1 ]; then
  PORT="$API" MODEL_ID="$MODEL_ID" ART="$ART" LIMIT="${SPLIT_LIMIT:-8}" \
    PROMPTS="$HERE/agent-transcripts.jsonl" python3 "$HERE/prefix.py" \
    || echo "PREFIX_BENCH {\"error\": \"measurement failed\"}"
fi
nsys_window 60 120
for WORKLOAD in $(echo "${SPLIT_WORKLOADS:-chat}" | tr , ' '); do
  [ "${SPLIT_PREFIX:-0}" = 1 ] && [ -z "${SPLIT_WORKLOADS:-}" ] && break
  case "$WORKLOAD" in
    chat) ARM="$ARM_LABEL" LIMIT="${SPLIT_LIMIT:-0}" PORT="$API" MODEL_ID="$MODEL_ID" TEMP=0 SPLIT=report \
            PROMPTS="$HERE/spec-prompts.jsonl" python3 "$HERE/measure.py" \
            || echo "DFLASH_BENCH {\"arm\": \"$ARM_LABEL\", \"error\": \"measurement failed\"}" ;;
    agent) ARM="agent_$ARM_LABEL" LIMIT="${SPLIT_LIMIT:-0}" PORT="$API" MODEL_ID="$MODEL_ID" TEMP=0 SPLIT=all \
            PROMPTS="$HERE/agent-transcripts.jsonl" python3 "$HERE/measure.py" \
            || echo "DFLASH_BENCH {\"arm\": \"agent_$ARM_LABEL\", \"error\": \"measurement failed\"}" ;;
    *) echo "unknown workload $WORKLOAD" >&2 ;;
  esac
done
net_paths after
kill "$RTT_SAMPLER" 2>/dev/null
python3 - "$ART/rtt-samples.txt" <<'PY' || true
import json, statistics, sys
rtts, paths = [], set()
for line in open(sys.argv[1]):
    for peer in line.split()[1:]:
        _, path, rtt = peer.rsplit(":", 2)
        paths.add(path)
        if rtt.isdigit(): rtts.append(int(rtt))
if rtts:
    rtts.sort()
    print("SPLIT_RTT " + json.dumps({"n": len(rtts), "min": rtts[0], "p50": statistics.median(rtts),
          "p90": rtts[int(len(rtts) * 0.9)], "max": rtts[-1], "paths": sorted(paths)}))
PY
# Errors from this node's serve log, so a failed arm explains itself in the job output.
grep -E '"level":"error"' "$LOG" | tail -5 | cut -c1-600 | sed 's/^/serve error: /' || true
SPANS_AFTER=$(curl -sf -m 5 "http://127.0.0.1:$CONSOLE/api/status" | python3 -c '
import json, sys
st = (json.load(sys.stdin).get("runtime") or {}).get("stages") or []
print(" ".join("%s-%s" % (s.get("layer_start"), s.get("layer_end")) for s in sorted(st, key=lambda s: s["stage_index"])))' 2>/dev/null || true)
echo "SPLIT_LAYOUT {\"stages\": $SPLIT_STAGES, \"spans\": \"$SPANS\", \"spans_after\": \"$SPANS_AFTER\", \"wire_delay_ms\": ${SPLIT_WIRE_DELAY_MS:-0}}"
echo '{"points": [], "provenance": {"stack_commit": "'"${JIANYANG_COMMIT:-}"'"}}' > "${JIANYANG_RESULT_PATH:-/dev/null}"
