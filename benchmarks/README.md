# Benchmarks

Each benchmark runs from the repository root as a module, with the devices
to compare as its arguments.

| Command | What it measures |
| --- | --- |
| `python3 -m benchmarks.prediction.kalman` | Compare Kalman smoothing into reusable arrays with constructing belief objects. Measures the backward pass including Python preparation and output. |
| `python3 -m benchmarks.prediction.categorical` | Compare elapsed prediction with repeated single-step CPU kernels for two and sixteen states. Use `--steps` and `--repeats` to vary the workload. Peak Python allocations exclude native storage. CPU outside the extension excludes binding work and cannot certify the Python budget alone. |
| `python3 -m benchmarks.teams` | CPU and wall time per 32-row training step, throughput and a digest of answers, input gradients and routing decisions as the number of experts grows. Add `--accumulate` for two 32-row routes per update, including one exploratory route and a digest of final expert parameters. |
| `python3 -m benchmarks.stateful` | Build the native benchmark with Stage1 (`--compiler` or `ELISAC`). Compare direct and dynamic dispatch for three stateful terms per batch. Checks all outputs before timing. Set `--rows`, `--batches` and `--repeats` to vary the workload. One extension call runs all batches with prepacked input and one batch of scratch. |
| `python3 -m benchmarks.objectives` | Compare CPU signal batches and individual objectives with identical inputs. Use `--rows` and `--repeats` to change the workload. The separate timing pass includes validation, packing, reports and timer overhead outside the extension. Time inside the extension includes Python binding work, so this measure alone cannot certify the Python CPU budget. |
| `python3 -m benchmarks.devices cpu metal` | Training on each device, here the CPU and Metal; name `cuda` or `rocm` for those backends. `--sweep` compares batch sizes, and `--phases` times each phase of a GPU's training step. |
| `python3 -m benchmarks.population cpu cuda` | A population against the number of networks trained together. |
| `python3 -m benchmarks.compare_torch cpu cuda` | The library beside the same training step in PyTorch, eager, compiled and, on CUDA, as one graph per chunk, and how far each one's weights end up from the library's. It needs PyTorch. |
| `python3 -m benchmarks.compare_backprop --device cuda` | A whole-sequence block update beside backpropagation through time in PyTorch, on one GPU. It needs PyTorch. |
| `python3 -m benchmarks.mnist1d_race --data mnist1d_data.pkl --arm ARM` | Training the MNIST-1D network to held-out accuracy with the library and with backpropagation in PyTorch, on one GPU. `--budgets 60,120,240` measures time to accuracy instead: the held-out accuracy each arm reaches in each budget of training seconds, its learning rate annealed within the budget. `--arm torch_fisher` takes the library's empirical-Fisher step in PyTorch ([`torch_fisher.py`](torch_fisher.py)), so that the library and PyTorch race on one algorithm. It needs PyTorch and the MNIST-1D pickle. |
| `python3 -m benchmarks.multilayer` | A multilayer network's training step on the CPU. |
| `python3 -m benchmarks.hidden_reward` | What a hidden layer learns from delayed rewards, beside one that stays fixed. `--start random` gives it ordinary initial weights instead of ones blind to the cue. |
| `python3 -m benchmarks.learning` | Whether the ways to learn do what they are for, each beside the same learner without it: rewards that come late, detail that does not matter, tasks that conflict, rules that change back, noise that cannot be learned, things out of sight and poor sensors. It takes about a minute. Name one, such as `conflict`, to run it alone, and use `--seeds` for more runs or `--json` for figures. |
| `python3 -m benchmarks.two_layer` | The median microseconds per step of a two-layer network. |

`torch_reference.py` is the library's training step in PyTorch, and
`backprop_reference.py` the network block learning trains, trained by
backpropagation through time. The tests check the first against the
library where PyTorch is installed. The library itself never needs
PyTorch.
