#!/usr/bin/env bash
# requant.sh SRC_FIRST_SHARD OUT_DIR DENSE_TYPE
# Writes a variant of a staged split GGUF in which every dense (non-expert) Q8_0 block tensor is
# requantized to DENSE_TYPE and every other tensor is copied byte for byte (llama-quantize only
# requantizes a tensor whose type changes). Builds Skippy's patched llama-quantize for the CPU at
# the Skippy release mesh-llm pins, since upstream llama.cpp does not know glm5-next.
# Prints REQUANT_SHARD <file> <sha256> for every output shard and REQUANT_FIRST <path>.
set -euo pipefail
SRC="$1"; OUT="$2"; DENSE="${3:-q5_k}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
read -r SK_URL SK_REV _ < <(bash "$REPO_ROOT/scripts/skippy-pin.sh")
WORK="$HOME/.cache/glm-requant"
SK="$WORK/skippy-$SK_REV"
mkdir -p "$WORK" "$OUT"
if [ -f "$OUT/.done" ]; then
  echo "requantized variant already present in $OUT"
else
  if [ ! -x "$SK/.deps/llama.cpp/build-cpu/bin/llama-quantize" ]; then
    [ -d "$SK/.git" ] || git clone -q "$SK_URL" "$SK"
    git -C "$SK" fetch -q origin "$SK_REV" 2>/dev/null || true
    git -C "$SK" checkout -q "$SK_REV"
    ( cd "$SK" && bash scripts/prepare-llama.sh pinned )
    cmake -S "$SK/.deps/llama.cpp" -B "$SK/.deps/llama.cpp/build-cpu" -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF >/dev/null
    cmake --build "$SK/.deps/llama.cpp/build-cpu" --target llama-quantize -j "$(nproc)" >/dev/null
  fi
  QUANT="$SK/.deps/llama.cpp/build-cpu/bin/llama-quantize"
  # One exact override per tensor: dense Q8_0 block tensors to DENSE, everything else its own type.
  PYTHONPATH="$SK/.deps/llama.cpp/gguf-py" python3 - "$SRC" "$DENSE" > "$OUT/tensor-types.txt" <<'PY'
import glob, os, re, sys
from gguf import GGUFReader
src, dense = sys.argv[1], sys.argv[2]
shards = sorted(glob.glob(re.sub(r"-00001-of-(\d+)\.gguf$", r"-*-of-\1.gguf", src)))
changed = kept = 0
for path in shards:
    for t in GGUFReader(path).tensors:
        cur = t.tensor_type.name.lower()
        new = dense if (t.name.startswith("blk.") and "_exps" not in t.name and cur == "q8_0") else cur
        changed += new != cur; kept += new == cur
        print(f"^{re.escape(t.name)}$={new}")
print(f"{changed} dense tensors to {dense}, {kept} kept", file=sys.stderr)
PY
  T0=$(date +%s)
  "$QUANT" --allow-requantize --keep-split --tensor-type-file "$OUT/tensor-types.txt" \
    "$SRC" "$OUT/GLM-5.3-Flash-dense-$DENSE.gguf" IQ4_XS "$(nproc)" > "$OUT/quantize.log" 2>&1 \
    || { tail -40 "$OUT/quantize.log" >&2; exit 1; }
  echo "requantized in $(( $(date +%s) - T0 ))s"
  touch "$OUT/.done"
fi
for f in "$OUT"/GLM-5.3-Flash-dense-"$DENSE"-*.gguf; do
  echo "REQUANT_SHARD $(basename "$f") $(sha256sum "$f" | cut -d' ' -f1)"
done
FIRST=$(ls "$OUT"/GLM-5.3-Flash-dense-"$DENSE"-00001-of-*.gguf)
python3 - "$OUT" "$(dirname "$SRC")" <<'PY' || true
import os, sys
for d in sys.argv[1:]:
    for root, _, files in os.walk(d, followlinks=True):
        for n in files:
            try:
                fd = os.open(os.path.join(root, n), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError:
                pass
PY
echo "REQUANT_FIRST $FIRST"
