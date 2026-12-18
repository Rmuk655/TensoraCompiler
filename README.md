# Tensora

Tensora is a small declarative language and compiler for machine-learning
computation graphs. A `.tns` program is written over a fixed set of
built-in tensor operators (`matmul`, `linear`, `relu`, `softmax`,
`conv2d`, and others); it has no loops and no user-defined functions.
The compiler statically checks shapes and types, builds a typed graph
IR, optimizes that graph, and lowers it through MLIR and LLVM to a JIT
run or a native object file. It targets forward (inference)
computation only.

What is in the repository:

- **Front end**: an ANTLR grammar (`grammar/Tensora.g4`), an AST
  builder, and a semantic analyzer that rejects shape and type errors
  before any code is generated.
- **Typed Computation Graph (TCG)**: the IR every later phase works on.
- **Six graph passes** (`src/optimization/GraphPasses.cpp`), run by a
  pass manager to a fixed point: dead-op elimination, reshape and
  transpose cancellation, shape folding, element-wise fusion, and
  linear+bias+activation fusion.
- **MLIR lowering** to `func`/`linalg`/`tensor`/`arith`/`scf`, a matmul
  tiling pass, and an optional affine/polyhedral path (`--polyhedral`).
- **A CLI driver** with one `--emit-*` flag per phase (tokens, parse
  tree, AST, symbols, graph before and after optimization, MLIR, LLVM IR).
- **Eight end-to-end demos**: models trained in PyTorch, exported as
  `.npy` weights, loaded with `--data-dir`, and run through Tensora; each
  checks its output against the PyTorch reference within floating-point
  tolerance. They range from a tabular MLP and a CNN classifier to a
  self-attention block taken from a pretrained ViT-Base
  (`google/vit-base-patch16-224[-in21k]`), checked at all 12 encoder
  layers.

Measured result: Level-2 matmul tiling runs a 1024x1024x1024 f32 matmul
1.94x to 1.99x faster than the untiled lowering at 64x64x64 tiles
(table under [Visualization, Independent Pipeline, and
Benchmarks](#visualization-independent-pipeline-and-benchmarks)).

Interop with PyTorch is at the data boundary only (`.npy` files).
Registering Tensora as a `torch.compile` backend is not built; see
[Known limitations](#known-limitations).

```mermaid
flowchart LR
    A[".tns source"] --> B["ANTLR lexer/parser"]
    B --> C["AST"]
    C --> D["Semantic analysis<br/>shape and type checks"]
    D --> E["Typed Computation Graph"]
    E --> F["6 graph passes<br/>to a fixed point"]
    F --> G["MLIR<br/>linalg / tensor / arith / scf"]
    G --> H["matmul tiling<br/>or affine path"]
    H --> I["LLVM IR"]
    I --> J["JIT run or<br/>native object"]
    W[".npy weights<br/>from PyTorch"] -.-> J
```

Quick start (Ubuntu with LLVM/MLIR 21; details below):

```bash
cmake -S . -B build && cmake --build build -j "$(nproc)"
ctest --test-dir build --output-on-failure
./build/tensora --run examples/mlp_concrete.tns
```

## Implementation and build


**Identity.** Source files use the `.tns` extension. The compiler binary
is `tensora` (built at `build/tensora`).

**Repository architecture.** `include/tensora/` and `src/` are organized
by compiler phase, with cross-phase representations in one `shared/`
location. See [§7.6 Repository](docs/development/07_DEVELOPMENT_ENVIRONMENT.md#76-repository)
for the actual current tree.

**Compiler pipeline (as implemented):**

``` text
source (.tns)
  -> ANTLR lexer (Tensora.g4)      -> token stream
  -> ANTLR parser (Tensora.g4)     -> parse tree
  -> AstBuilder (src/parser/)      -> AST
  -> SemanticAnalyzer              -> Typed Computation Graph (TCG)
  -> Level-1 graph passes          -> optimized TCG
  -> MlirLowerer                   -> MLIR (func/linalg/tensor/arith/scf)
  -> Level-2 matmul tiling pass    -> tiled MLIR
  -> standard MLIR/LLVM pipeline   -> LLVM IR
  -> JIT execution or native object file
```

**One-time setup after cloning.** Install the system packages first
(`setup-dev.sh` deliberately does not `sudo`-install them), then run it
to verify the toolchain against
[docs/development/DEPENDENCIES.md](docs/development/DEPENDENCIES.md) and
print the next commands:

``` bash
sudo apt install -y build-essential cmake default-jre llvm-21-dev libmlir-21-dev mlir-21-tools
./tools/setup-dev.sh          # add --demos to also set up the PyTorch demo venv (large)
```

**Canonical build and test:**

``` bash
cmake -S . -B build                 # Configure project and generate build files
cmake --build build -j "$(nproc)"   # Compile and link, one job per core (default is 1 job -- serial)
ctest --test-dir build --output-on-failure # Run tests and show output for failed tests
```

(or `make build` / `make test`). First configure needs internet access:
CMake fetches the ANTLR jar and C++ runtime via `FetchContent`. See
[docs/development/BUILD.md](docs/development/BUILD.md) for the full
build/test commands, including building or testing one compiler phase
at a time (`make test-lexer`, `make test-parser`, etc.), and
[docs/development/07_DEVELOPMENT_ENVIRONMENT.md](docs/development/07_DEVELOPMENT_ENVIRONMENT.md)
for the toolchain policy (platform, compiler, LLVM/MLIR version,
warnings, debugging, git workflow).

# Compiler Demos

These demos exercise the **compiler itself** — no real-world trained
model involved (for that, see [Real-World Inference
Demos](#real-world-inference-demos) below). Together they make up
`make compiler-demos`. Each script is a thin wrapper around the real,
tested artifacts — the `tensora` CLI driver
([`src/driver/main.cpp`](src/driver/main.cpp)) and the `test_passes`
CTest binary
([`tests/optimization/test_passes.cpp`](tests/optimization/test_passes.cpp))
— not a separate copy of any compiler logic. Run from the repository
root after building (`cmake --build build`); each script accepts an
optional `.tns` file as its first argument (defaults to a sensible
example under `examples/`) and an optional build-directory path as its
second argument (defaults to `build`).

## One demo per phase

`make example` (alias `make examples`) runs all six below in order;
each is also its own target (`make lexer-example` … `make
codegen-example`, `make final-example`).

| Script | Phase | What it runs |
|---|---|---|
| `demos/01_lexer_demo.sh` | Lexer | `tensora --emit-tokens` |
| `demos/02_parser_demo.sh` | Parser | `tensora --emit-parse-tree`, `--emit-ast`, `--emit-ast-dot` |
| `demos/03_semantic_demo.sh` | Semantic analysis | `tensora --check`, `--emit-symbols`, `--emit-graph`, `--emit-graph-dot`, `--explain` |
| `demos/04_optimization_demo.sh` | Level-1 graph optimization | `tensora --emit-optimized-graph`; `test_passes` on named pass cases (positive + near-miss) |
| `demos/05_codegen_demo.sh` | Lowering + Level-2 tiling | `tensora --emit-mlir`, `--emit-llvm` |
| `demos/06_final_compiler_demo.sh` | Full pipeline | `tensora --run` and `-o` across MLP / tiled matmul / CNN / attention |

Each `--emit-*` flag above dumps one stage on its own (tokens, parse
tree, AST, symbol table, TCG before/after optimization, MLIR, LLVM IR)
— useful for debugging or demoing a single phase without running the
whole pipeline.

The `--polyhedral` flag is an optional lowering path: it runs `linalg`
through the MLIR affine dialect and one real polyhedral pass
(`affine-loop-tile`) instead of the default loop lowering. It gives the
same result on every runnable example (see
[docs/architecture/DECISIONS.md](docs/architecture/DECISIONS.md), ARCH-018);
it exists to prove Tensora's output can drive polyhedral optimization,
not to change what any program computes.

## Visualization, Independent Pipeline, and Benchmarks

Three more demos, still part of `make compiler-demos`. Each is its own
`make` target too, and skips itself if its tools are absent:

``` bash
make viz              # demos/08 -- render AST / TCG (before+after opt) / MLIR DAG to PNGs (needs Graphviz `dot`)
make demo-independent # demos/07 -- feed Tensora's emitted MLIR/LLVM IR to upstream mlir-opt/llc/lli, same math
make benchmark        # measure Level-2 matmul-tiling speedup (not a CTest; see 07_DEVELOPMENT_ENVIRONMENT.md)
```

Measured tiling speedup (1024x1024x1024 f32 matmul, best of 5 runs per
config, results checked against the untiled output; Intel i7-13700H,
WSL2, LLVM/MLIR 21; two separate runs):

| Tile size | Time (s) | Speedup vs untiled |
|---|---|---|
| untiled | 2.28 to 2.36 | 1.00x |
| 16x16x16 | 1.24 to 1.30 | 1.82x to 1.83x |
| 32x32x32 | 1.22 to 1.25 | 1.88x to 1.89x |
| 64x64x64 | 1.18 to 1.19 | **1.94x to 1.99x** |

`make viz` gives the clearest picture of optimization: the Typed
Computation Graph *before* and *after* the Level-1 passes, side by
side. `make demo-independent` feeds Tensora's own emitted MLIR/LLVM IR
to real, external tools (`mlir-opt`, `llc`, `lli`) and checks they
compute the same result — proof the IR is standards-compliant, not
just self-consistent inside Tensora.

Both demos are for exploration, not correctness-checking: the CTest
suite is what actually asserts correctness (`test_passes`, plus the
gated `INT-IR-*-STD` cases that already do what `demo-independent`
shows, as an automated check). Demo and test both read the same
`examples/optimizations/*.tns` files, so they can't silently drift
apart, and `demos/04_optimization_demo.sh` runs the real `test_passes`
binary itself at the end rather than re-implementing any of its checks.

# Real-World Inference Demos

Eight demos (in order of difficulty, below) take recognizable real
inputs, use genuine PyTorch-trained parameters, run the whole
computation through Tensora (source → TCG → optimization → MLIR →
LLVM → native execution), and check the result against a PyTorch
reference. **Each needs its weights and inputs prepared once first**,
on a machine with PyTorch
([`tools/models/requirements.txt`](tools/models/requirements.txt)); the
demo runners themselves need only numpy. `make setup-tensora-demos`
(alias `make setup-demos`) runs every preparation script below in one
command (needs internet access and ~350MB of disk, one time, for the
ViT checkpoint). It's safe to re-run: each script is skipped if its
`demos/artifacts/<name>/eval/` already exists, so re-running never
redoes a download/training step that already finished; delete a
specific demo's `demos/artifacts/<name>/` directory to force it to
redo that one demo from scratch:

``` bash
make setup-tensora-demos
```

which is equivalent to running these one time, each of which trains
(or, for the ViT demo, downloads) a model once and exports its
weights plus held-out inputs as `.npy` files under `demos/artifacts/`:

``` bash
python3 tools/models/prepare_mlp_demo.py            # tabular MLP
python3 tools/models/prepare_stl10_demo.py          # STL-10 CNN
python3 tools/models/prepare_grid_detector_demo.py  # fixed-grid CNN detector, synthetic shapes (no download)
python3 tools/models/prepare_grid_detector_real_demo.py # same detector family, real VOC photographs (needs internet)
python3 tools/models/prepare_text_attn_demo.py      # single-head attention text classifier
python3 tools/models/prepare_relational_demo.py     # multi-head-shaped attention, 2-hop relational reasoning (course eligibility)
python3 tools/models/prepare_vit_attention_demo.py  # downloads real pretrained ViT-Base (google/vit-base-patch16-224-in21k),
                                                     # extracts one real attention block's weights + hidden state
                                                     # (needs internet access once; transformers/safetensors/pillow
                                                     # are already in tools/models/requirements.txt)
```

`demo-vit-attention-substitution` prepares (and downloads) its own
separate checkpoint on first run —
`google/vit-base-patch16-224` (a real ImageNet-1k *classifier*, unlike
the headless `-in21k` encoder above) — via
`tools/models/prepare_vit_substitution_demo.py`; it is not part of
`setup-tensora-demos` because, unlike every other demo here, it also
needs a built `tensora` binary at prep time (it shells out to it
directly to recompute one block), not only numpy.

`prepare_vit_attention_demo.py` also accepts two overrides, forwarded
through `make prep-vit-attention IMAGE=... LAYER=...` or set directly
as environment variables `TENSORA_VIT_IMAGE` (a local file path or an
http(s) URL) and `TENSORA_VIT_LAYER` (`0`-`11`), so trying a different
photo or encoder layer doesn't need editing the script.

## The demos, in order of difficulty

| # | `make` target | Data | Demonstrates |
|---|---|---|---|
| 1 | `demo-mlp-placement` | tabular, trained from scratch | simplest case: `linear`→`relu`→`linear` binary classifier (student placement eligibility) |
| 2 | `demo-cnn-image-classifier` | real photos (STL-10), trained from scratch | whole-image classification, 10 classes — "**what** is in this image" |
| 3 | `demo-cnn-grid-detector` | synthetic shapes, trained from scratch | fixed-grid object *localization* — "**what and where**" — over a toy 32x32 image; the minimal example this task family needs |
| 4 | `demo-cnn-grid-detector-real` | real photos (Pascal VOC 2012), trained from scratch | the same fixed-grid localization task, but on real, human-annotated photographs at finer (16x16) resolution — harder data, honestly weaker precision |
| 5 | `demo-attn-text-classifier` | synthetic sentences, trained from scratch | single-head self-attention, topic classification |
| 6 | `demo-attn-relational` | synthetic sequences, trained from scratch | two-hop relational reasoning (course eligibility) — the answer is never stated directly, only chainable from two separate facts |
| 7 | `demo-vit-attention` | real photo, real pretrained weights | one self-attention block (12-head, 768-dim) from a genuine pretrained ViT-Base checkpoint, checked against that model's own output, independently at all 12 encoder layers, plus an optional visualization |
| 8 | `demo-vit-attention-substitution` | 5 real photos, real pretrained weights | splices Tensora's own recomputation of one block into a **live** real ImageNet-1k classifier mid-inference and shows the real-world prediction survives, on 5 visibly different photographs |

``` bash
make demo-mlp-placement               # tabular MLP: linear->relu->linear binary classifier
make demo-cnn-image-classifier        # whole-image "what is it" classification (STL-10 photos)
make demo-cnn-grid-detector           # toy "what AND where": fixed-grid localization on synthetic shapes
make demo-cnn-grid-detector-real      # same grid localization, on real annotated VOC photographs
make demo-attn-text-classifier        # single-head self-attention topic classifier
make demo-attn-relational             # two-hop relational reasoning, course eligibility
make demo-vit-attention               # one real ViT-Base attention block vs. the real model's own output, all 12 layers, plus optional viz
make demo-vit-attention-substitution  # splices Tensora's block into a live pretrained classifier and checks the prediction survives
```

`make tensora-demos` runs all eight in this order; it skips (with a
message) any demo whose artifacts have not been prepared (or, for the
substitution demo, whose `transformers` dependency is not installed),
so it still succeeds on a fresh clone. `make demo` (alias `make demos`)
runs `compiler-demos` and `tensora-demos` together — every demo in the
repository, one command.

Real values reach the compiled graph through `tensora --run --data-dir`
(one float32 `.npy` per input/weight); see
[docs/development/BUILD.md](docs/development/BUILD.md).

### 1-2: tabular MLP, whole-image CNN classification

Straightforward feed-forward and convolutional classifiers, trained on
real (STL-10) or realistic tabular data — the baseline "does Tensora
run a real trained model correctly" case the harder demos build on.

### 3-4: object detection — "what AND where"

Plain classification (demos 1-2) only answers "what is in this image."
`demo-cnn-grid-detector` answers "what, **and where**": a 4x4-grid,
per-cell detector over a toy 32x32 image, YOLO-style but simplified
(one object per cell, so no duplicate-box cleanup is needed).
`demo-cnn-grid-detector-real` is the same idea on real Pascal VOC 2012
photographs at a finer 16x16 grid — Tensora's output still matches
PyTorch exactly, but the small model itself (trained on only ~1,000
real photos) is honestly not very accurate (finds a real object only
about half the time); the printed stats report that plainly rather
than hiding it.

### 5-6: self-attention — the mechanism behind Transformers

`demo-attn-text-classifier` answers "what topic is this sentence
about?" (weather / food / sports) using single-head self-attention —
the same core building block inside every Transformer model (GPT,
BERT, ViT), just at toy scale.

`demo-attn-relational` is a harder task, and a different *kind* of
task, not just a bigger one: given real, natural-language sentences
about which courses a student has already completed and which
prerequisite each candidate course needs — drawn from a 24-course pool
with randomized names, phrasing, and distractor facts, not a fixed
symbol table — say which course the student can now take. The answer
is never stated in the input; it takes two chained attention/lookup
steps (read what's completed, then check each candidate's requirement
against it) to find it. v1 Tensora has no embedding/gather/tokenizer
op, so every sentence is turned into a float vector by a from-scratch
word-embedding + mean-pool encoder entirely in PyTorch before Tensora
ever runs. That's a genuinely harder problem than a single key-value
lookup, and the trained model is honestly imperfect at it (~55-60%
accuracy against ground truth, well above the 1/6 ~ 17% chance rate) —
this demo checks that Tensora reproduces that same, imperfect model
exactly, not that the task itself is solved perfectly.
See [docs/development/BUILD.md](docs/development/BUILD.md) for how to
read this demo's output.

### 7-8: a real pretrained Transformer (ViT-Base)

Demos 1-6 train their own small model from scratch. Demos 7-8 instead
borrow real, pretrained weights from a genuine, publicly available
Transformer — Google's ViT-Base image model — and check that Tensora
computes exactly what that real model computes.

`make demo-vit-attention` recomputes one real self-attention block from
ViT-Base and checks it against that model's own output on a real
photograph, repeats that check independently for **all 12 layers**
(`PASS 12/12`), and, if `matplotlib` is installed, renders pictures of
what that block is actually looking at in the photo (each panel
labeled to show whether Tensora computed it or it's reference-only
PyTorch data) — see
[docs/development/BUILD.md](docs/development/BUILD.md) for what each
figure means.

`make demo-vit-attention-substitution` goes further: it takes a full,
live, pretrained ImageNet classifier, swaps one of its internal
attention blocks for Tensora's own computation of that block
mid-inference, and runs 5 real photographs (dog, car, elephant,
airplane, cat) through it. On all 5, the prediction is unchanged
(final-logit error ~1e-6) — Tensora's output works as a drop-in
replacement for that block inside a real model, not only a numerical
match in isolation. This demo prepares its own checkpoint on first run
(separate from `setup-tensora-demos`, since it also needs a *built*
`tensora` binary at prep time, not only numpy) — see the script's
header for the one-time setup.

For a deeper explanation of each demo's output and design choices, see
[docs/development/BUILD.md § "Reading the real-world demo output in
depth"](docs/development/BUILD.md#reading-the-real-world-demo-output-in-depth).

## Known limitations

- `--emit-mlir`/`--emit-llvm`/`--run`/`-o` need **concrete**
  (non-symbolic) shapes (see `docs/testing/TEST_MATRIX.md` LOW-005).
  Use `examples/mlp_concrete.tns`, not `examples/mlp.tns`, for those
  stages.
- `--run`/`-o` only execute tensors up to rank 8 (see
  `MAX_SUPPORTED_RANK` in `src/driver/main.cpp`) — this is a limit of
  that JIT-execution CLI helper, not of the language or the MLIR/LLVM
  lowering (which have no rank cap themselves). Some finite,
  compile-time ceiling is inherent to how that helper marshals data
  into MLIR's memref ABI, but rank 8 is a generous margin above rank 4,
  the highest rank any current example/demo needs (ViT-Base's 12-head
  batched attention); raising it further is a one-line change to that
  constant, since the dispatch code tries every rank up to it
  automatically (no per-rank code to add by hand).
- The Transformer demos are a self-attention **classifier**, a
  self-attention **relational-reasoning** model, and one real
  self-attention block from a genuine pretrained ViT-Base, all run
  through Tensora's existing operators — a full pretrained
  BERT/DistilBERT QA model needs operators Tensora does not yet have
  (embedding/gather, layernorm, GELU, integer tensors); to be
  considered in future.
- The only way to get data into a compiled Tensora program today is
  `.npy` files (`--data-dir`) — there is no in-memory way to hand
  Tensora a live tensor from another process. Making Tensora a
  first-class interop target (for example, a PyTorch custom op that
  passes tensors directly, no file round-trip) is needed for Tensora to
  be useful across wider use cases; to be considered in future.
