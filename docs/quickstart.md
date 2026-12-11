# Get started with Elisa Learn

## Try the delayed-reward playground

Save the [recorded playground](assets/delayed-reward-playground.html) and
open it in a browser. On GitHub, choose **Download raw file**. Change the
number of waits or training trials, then show the comparison. The file
contains experiments recorded by Elisa Learn and works offline.
Choose **Save JSON** to get the settings and per-seed learning curves.

To train on your machine and try your own seed or trace decay, install
a prebuilt wheel that matches your CPython version and operating system.
For example, a wheel with `cp312` in the name needs CPython 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./elisa_learn-0.1.0-cp312-cp312-macosx_13_0_arm64.whl
elisa-learn playground
```

Replace the example wheel path with the file you downloaded. In
PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.
Wheels contain the native CPU backend and need no Elisa compiler at
installation time. The playground listens only on your own computer.
Press Ctrl+C in the terminal to stop it.

Try zero waits first. Both learners get feedback while making the
choice and can learn from it. Then try three waits. An eligibility
trace keeps the earlier choice eligible for the later reward. The chart
shows the policy's probability of choosing the rewarding door, averaged
over five training seeds. It starts at 50%.

## Repeat an experiment from the command line

```sh
elisa-learn demo --delay 6 --episodes 40 --trace-decay 0.95 --seed 12 --json > trial.json
```

The JSON includes the backend and build fingerprint, experiment version,
adjustable settings, individual seeds and curves, and training time.
The recorded preview also exports settings and curves for the selected
prefix of the original run. Use the same wheel and command to reproduce
the curves. Runtime depends on the machine.

You can make the browser preview from your installed build with
`elisa-learn playground --export delayed-reward-playground.html`.
The export records all supported delay settings at trace decay 0.9
with five fixed seeds. It creates a new file.

## Connect your own environment

The [editable Python example](../examples/delayed_reward.py) uses the
same public APIs as the playground. Replace its toy observations and
rewards with your environment's outputs. For a continuing transition,
provide the next observation when you report the reward. For an episode
that has actually ended, report `terminated=True`.

| If you want to… | Use |
| --- | --- |
| Train against labels or fixed targets | [MultilayerGLE](../README.md#train-a-model) |
| Train a policy from discrete actions and rewards | [ActorCritic](delayed_rewards.md) |
| Train EVLE to predict the effects of executed actions | [SuccessorPredictor](predictive_learning.md) |
| Train a network from your own objectives | [SignalTrainer](signals.md) |
| Train a policy in many environments at once | [PolicyTrainer](rollouts.md) |
| Learn several possible results of an action | [OutcomeSuccessor](outcome_successors.md) |
| Search over predicted effects or gather information | [SuccessorPlanner](successor_planning.md) |
| Compare quality, memory, and compute with matched seeds | [Benchmarks](../benchmarks/README.md) |

## Build from source

In a checkout, build the CPU backend with a compatible
[Elisa Stage1 compiler](https://github.com/torarinvik/Elisa-compiler)
and CPython development headers.

```sh
make
PYTHONPATH=src python3 -m elisa_latent_equilibrium playground
```

You can also build a wheel for the active CPython interpreter with
`python -m pip wheel . --no-deps -w dist`. Set
`ELISAC=/path/to/elisac-stage1` on the build command if the compiler is
outside `PATH`. Build and import the extension using the same interpreter.
For example, use `make -B PYTHON=python3.14` to rebuild a checkout for
Python 3.14. On Windows, use an MSYS2 CLANGARM64 or CLANG64 shell for
`make`, and point `PYTHON` at Windows CPython.

| Device | Requirements | Build |
| --- | --- | --- |
| CPU | Elisa Stage1 with Python module support and CPython headers | `make` |
| Metal | Apple Silicon, macOS 13.3 or newer, Xcode tools, and an Elisa Stage1 with Metal support | `make metal` |
| CUDA | Linux, an NVIDIA GPU, cuBLAS, cuSOLVER, a C linker, and an Elisa Stage1 with PTX support | `make cuda` |
| ROCm | Linux, a ROCm-supported AMD GPU, HIP, hipBLAS, rocSOLVER, a C linker, and an Elisa Stage1 with HSACO support | `make rocm` |

See [backends](backends.md) for details. Set `CUDA_LIBRARIES` if cuBLAS
and cuSOLVER are outside `/usr/local/cuda/lib64`, and `ROCM_PATH` if ROCm
is outside `/opt/rocm`. Use `make cross` with Zig to check cross-builds
for Linux x86-64 and ARM64.

Build a GPU from the checkout, then run the original regression example
with the appropriate device. It trains a two-layer network, saves and
reloads a checkpoint, and reports held-out loss.

```sh
PYTHONPATH=src python3 -m examples.regression --device metal
```

`available_devices()` lists usable backends, starting with `"cpu"`
when built. A GPU backend name chooses its default device. Use a suffix
such as `device="cuda:1"` to select a specific GPU, and use
`device_count("cuda")` to see how many devices its driver lists.
