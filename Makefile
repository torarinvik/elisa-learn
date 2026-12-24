.DELETE_ON_ERROR:

ELISAC ?= elisac-stage1
PYTHON ?= python3

CPU_SOURCES := src/cpu.elisa $(wildcard src/*.elisa) $(filter-out src/gpu/%,$(wildcard src/*/*.elisa))

# Python loads extension modules named .pyd on Windows and .so elsewhere.
CPU_MODULE := src/elisa_learn/_cpu$(if $(filter Windows_NT,$(OS)),.pyd,.so)

# A Mac's own library takes the large matrix products.
CPU_LIBRARIES := $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-link "-framework Accelerate")

# Which compiler built what is there.
COMPILER_STAMP := build/compiler

$(CPU_MODULE): $(CPU_SOURCES) $(COMPILER_STAMP)
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -O2 -emit pymodule-so $(CPU_LIBRARIES) -o "$@" "$<"

# The stamp changes only when the compiler does, and everything that the compiler writes depends on it. Where there is
# no compiler, what was built stays as it is, so a stamp that is missing there gets an old date.
.PHONY: look-at-compiler
$(COMPILER_STAMP): look-at-compiler
	@mkdir -p build
	@new="$@.$$$$"; if scripts/compiler_identity.sh "$(ELISAC)" > "$$new"; then \
		if cmp -s "$$new" "$@"; then rm -f "$$new"; else mv -f "$$new" "$@"; fi; \
	else \
		rm -f "$$new"; [ -f "$@" ] || touch -t 197001020000 "$@"; \
	fi

.PHONY: test-native-estimation
test-native-estimation:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_estimation tests/estimation/extended.elisa
	./build/test_estimation
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_trust tests/estimation/trust.elisa
	./build/test_trust
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_watching tests/estimation/watching.elisa
	./build/test_watching
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_keeping tests/estimation/keeping.elisa
	./build/test_keeping
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_centered_fit tests/estimation/centered_fit.elisa
	./build/test_centered_fit
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_prototypes tests/estimation/prototypes.elisa
	./build/test_prototypes
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_log_weights tests/estimation/log_weights.elisa
	./build/test_log_weights
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_similarity tests/estimation/similarity.elisa
	./build/test_similarity
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_binomial tests/estimation/binomial.elisa
	./build/test_binomial
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_softmax tests/estimation/softmax.elisa
	./build/test_softmax
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_log_mixture tests/estimation/log_mixture.elisa
	./build/test_log_mixture
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_partitions tests/estimation/partitions.elisa
	./build/test_partitions
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_temperature tests/estimation/temperature.elisa
	./build/test_temperature
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_particles tests/estimation/particles.elisa
	./build/test_particles
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_mixtures tests/estimation/mixtures.elisa
	./build/test_mixtures
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_plan_scores tests/models/planning.elisa
	./build/test_plan_scores
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_bandits tests/exploration/bandits.elisa
	./build/test_bandits
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_tuner tests/exploration/tuner.elisa
	./build/test_tuner
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_curiosity tests/exploration/curiosity.elisa
	./build/test_curiosity
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_learning_on tests/plasticity/learning_on.elisa
	./build/test_learning_on
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_learning_on_checkpoints tests/plasticity/learning_on_checkpoints.elisa
	./build/test_learning_on_checkpoints
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_gate_learning tests/plasticity/gate_learning.elisa
	./build/test_gate_learning
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_importance_learning tests/plasticity/importance_learning.elisa
	./build/test_importance_learning
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_fitted_contexts tests/plasticity/fitted_contexts.elisa
	./build/test_fitted_contexts
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_sample_sets tests/samples/sample_sets.elisa
	./build/test_sample_sets
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_fit_history tests/networks/fit_history.elisa
	./build/test_fit_history
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_successor_predictor tests/prediction/successor_predictor.elisa
	./build/test_successor_predictor

.PHONY: test-native-matrices
test-native-matrices:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_matrices tests/matrices/system_library.elisa
	./build/test_matrices
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_hyperbolic_tangent tests/matrices/hyperbolic_tangent.elisa
	./build/test_hyperbolic_tangent

.PHONY: test-native-experts
test-native-experts:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_experts tests/experts/blocks.elisa
	./build/test_experts
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_fused_experts tests/experts/fused.elisa
	./build/test_fused_experts
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_expert_mixtures tests/experts/mixtures.elisa
	./build/test_expert_mixtures
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o build/test_teams tests/experts/teams.elisa
	./build/test_teams
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_owned_actor tests/reinforcement/owned_actor.elisa
	./build/test_owned_actor
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_critics tests/reinforcement/critics.elisa
	./build/test_critics
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_world_planner tests/models/world_planner.elisa
	./build/test_world_planner
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_actor_teams tests/experts/actor_teams.elisa
	./build/test_actor_teams

.PHONY: test-native-memory
test-native-memory:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_learning_owners tests/memory/learning_owners.elisa
	./build/test_learning_owners
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_acting_owners tests/memory/acting_owners.elisa
	./build/test_acting_owners

.PHONY: test-native-blocks
test-native-blocks:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_block_pauses tests/training/block_pauses.elisa
	./build/test_block_pauses

.PHONY: test-native-networks
test-native-networks:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_owned_networks tests/networks/owned.elisa
	./build/test_owned_networks
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_network_handles tests/networks/handles.elisa
	./build/test_network_handles
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_scored_fit tests/networks/scored_fit.elisa
	./build/test_scored_fit
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_learner_fit tests/networks/learner_fit.elisa
	./build/test_learner_fit
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_populations tests/networks/populations.elisa
	./build/test_populations
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_coupled_layers tests/networks/coupled.elisa
	./build/test_coupled_layers

# Networks on the GPU whose backend was built.
.PHONY: test-native-devices
test-native-devices:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_device_networks tests/training/device_networks.elisa
	./build/test_device_networks $(BUILT_GPU)
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_device_replay tests/training/device_replay.elisa
	./build/test_device_replay $(BUILT_GPU)
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_device_practice tests/training/device_practice.elisa
	./build/test_device_practice $(BUILT_GPU)
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_device_trials tests/training/device_trials.elisa
	./build/test_device_trials $(BUILT_GPU)
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_gpu_training tests/training/gpu_training.elisa
	./build/test_gpu_training $(BUILT_GPU) build/gpu_training.bin
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_device_copies tests/memory/device_copies.elisa
	./build/test_device_copies $(BUILT_GPU)

.PHONY: test-native-rows
test-native-rows:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_practice tests/credit/practice.elisa
	./build/test_practice
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_signal_trainer tests/credit/signal_trainer.elisa
	./build/test_signal_trainer
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_signal_checkpoint tests/credit/signal_checkpoint.elisa
	./build/test_signal_checkpoint
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_guarded_steps tests/plasticity/guarded_steps.elisa
	./build/test_guarded_steps
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_neuron_learning tests/plasticity/neuron_learning.elisa
	./build/test_neuron_learning
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_adaptive_capacity tests/plasticity/adaptive_capacity.elisa
	./build/test_adaptive_capacity

.PHONY: test-native-objectives
test-native-objectives:
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe $(CPU_LIBRARIES) -o build/test_objectives tests/objectives/custom.elisa
	./build/test_objectives
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_outcomes tests/objectives/outcomes.elisa
	./build/test_outcomes
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o build/test_grouping tests/objectives/grouping.elisa
	./build/test_grouping
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe $(CPU_LIBRARIES) -o build/test_ready_objectives tests/objectives/ready.elisa
	./build/test_ready_objectives

.PHONY: test
test: $(CPU_MODULE) library
	PYTHONPATH="src$${PYTHONPATH:+:$$PYTHONPATH}" "$(PYTHON)" -m unittest discover -s tests -v

# What needs no compiler: ruff on the code, which wants every function typed, that no lambda is assigned, that no
# Python file loops more than its entry in tests/python_loops.txt, and that the C interface still has what
# tests/published_interface.txt lists.
# The private packages import what they pass on, F402 still has older findings, and options that a function only
# passes on may be of any type.
RUFF ?= ruff

.PHONY: check
check:
	$(RUFF) check --select E4,E7,E9,F,ANN --ignore F402 --per-file-ignores '__init__.py:F401' \
		--config 'lint.flake8-annotations.allow-star-arg-any = true' .
	"$(PYTHON)" tests/test_assigned_lambdas.py
	"$(PYTHON)" tests/test_python_loops.py
	"$(PYTHON)" tests/test_published_interface.py

# The GPU tests under NVIDIA's compute-sanitizer: a run fails where any kernel or copy reaches device memory outside
# an allocation (memcheck) or reads device memory that nothing wrote (initcheck). Calls that CUDA refuses are left to
# the tests, which make some on purpose.
COMPUTE_SANITIZER ?= compute-sanitizer

.PHONY: sanitize-cuda
sanitize-cuda: cuda
	for tool in memcheck initcheck; do \
		PYTHONPATH="src:tests$${PYTHONPATH:+:$$PYTHONPATH}" ELISA_TEST_DEVICE=cuda "$(COMPUTE_SANITIZER)" --tool $$tool \
			--report-api-errors no --error-exitcode 1 --print-limit 20 "$(PYTHON)" -m unittest discover -s tests/backends -t tests || exit 1; \
	done

.PHONY: metal
metal: src/elisa_learn/_metal.dylib

METAL_HOST_SOURCES := src/gpu/metal/metal.elisa src/gpu/passes.elisa src/gpu/pass_plan.elisa src/objectives/grouping.elisa src/control/cancellation.elisa src/gpu/metal/metal_host.elisa src/gpu/metal/metal_kernels.elisa src/gpu/metal/metal_schedule.elisa src/gpu/metal/metal_commands.elisa src/gpu/metal/metal_matrices.elisa src/gpu/metal/metal_spans.elisa src/gpu/metal/metal_halves.elisa src/gpu/metal/metal_blocks.elisa src/gpu/metal/metal_newton.elisa src/gpu/metal/metal_newton_halves.elisa src/gpu/metal/metal_newton_covers.elisa src/gpu/metal/metal_newton_inverse.elisa src/gpu/metal/metal_newton_lapack.elisa src/gpu/metal/metal_kept.elisa src/gpu/metal/metal_examples.elisa src/gpu/metal/metal_sequences.elisa src/gpu/metal/metal_segments.elisa src/gpu/newton/newton_layout.elisa src/matrices/newton_blocks.elisa src/gpu/blocks/sequence_plan.elisa src/gpu/blocks/block_examples.elisa src/gpu/blocks/span_plan.elisa src/gpu/blocks/half_places.elisa src/gpu/blocks/half_narrowings.elisa src/gpu/blocks/half_layout.elisa src/gpu/blocks/block_host.elisa src/gpu/blocks/block_layout.elisa src/gpu/metal/objc_runtime.elisa src/gpu/host_views.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa
# The Metal kernels of training, which share the work of training with the CUDA and ROCm kernels.
METAL_KERNEL_SOURCES := src/gpu/metal/metal_training_kernels.elisa src/gpu/metal/metal_segments.elisa src/gpu/training.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa
# The kernels of block learning, which every GPU backend compiles from the same source.
BLOCK_KERNEL_SOURCES := src/gpu/blocks/block_kernels.elisa src/gpu/blocks/block_examples.elisa src/gpu/blocks/block_halves.elisa src/gpu/blocks/half_layout.elisa src/gpu/blocks/block_tape.elisa src/gpu/blocks/block_wavefront.elisa src/gpu/blocks/block_span.elisa src/gpu/newton/newton_kernels.elisa src/gpu/newton/newton_inverse.elisa src/gpu/newton/newton_layout.elisa src/matrices/newton_blocks.elisa src/gpu/blocks/block_credit.elisa src/gpu/blocks/block_activity.elisa src/gpu/blocks/block_gradient.elisa src/gpu/blocks/block_scratch.elisa src/gpu/blocks/block_layout.elisa src/gpu/training.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa

build/metal_host.o: $(METAL_HOST_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

# The kernels are written in Elisa and compiled to Metal Shading Language, which the device compiles from these files.
src/elisa_learn/_metal.dylib: build/metal_host.o build/training_kernels.metal build/block_kernels.metal
	$(CC) -dynamiclib -o "$@" "$<" -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate
	mkdir -p src/elisa_learn/_metal_sources
	cp build/training_kernels.metal build/block_kernels.metal src/elisa_learn/_metal_sources/

build/training_kernels.metal: $(METAL_KERNEL_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -emit msl -o "$@" "$<"

build/block_kernels.metal: $(BLOCK_KERNEL_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -emit msl -o "$@" "$<"

# The GPU host and kernels the CUDA and ROCm backends share. The block kernels are compiled apart, and a trainer
# loads them the first time it learns in blocks.
GPU_HOST_SOURCES := src/gpu/gpu_session.elisa src/gpu/passes.elisa src/gpu/pass_plan.elisa src/objectives/grouping.elisa src/control/cancellation.elisa src/gpu/gpu_copies.elisa src/gpu/host_views.elisa src/gpu/gpu_sequences.elisa src/gpu/blocks/sequence_plan.elisa src/gpu/blocks/block_examples.elisa src/gpu/gpu_host.elisa src/gpu/gpu_matrices.elisa src/gpu/gpu_blocks.elisa src/gpu/gpu_spans.elisa src/gpu/blocks/span_plan.elisa src/gpu/gpu_halves.elisa src/gpu/blocks/half_places.elisa src/gpu/blocks/half_narrowings.elisa src/gpu/blocks/half_layout.elisa src/gpu/newton/newton_host.elisa src/gpu/newton/newton_lanes.elisa src/gpu/newton/newton_layout.elisa src/matrices/newton_blocks.elisa src/gpu/blocks/block_host.elisa src/gpu/blocks/block_layout.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa
GPU_KERNEL_SOURCES := src/gpu/gpu_kernels.elisa src/gpu/training.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa

# Where the CUDA toolkit keeps cuBLAS.
CUDA_LIBRARIES ?= /usr/local/cuda/lib64
# The oldest GPU generation the kernels must run on.
CUDA_KERNEL_TARGET ?= sm_70

.PHONY: cuda
cuda: src/elisa_learn/_cuda.so src/elisa_learn/_cuda_kernels.ptx src/elisa_learn/_cuda_block_kernels.ptx

build/cuda_host.o: src/gpu/cuda.elisa src/gpu/cuda_driver.elisa $(GPU_HOST_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

src/elisa_learn/_cuda.so: build/cuda_host.o
	$(CC) -shared -o "$@" "$<" -L"$(CUDA_LIBRARIES)" -Wl,-rpath,"$(CUDA_LIBRARIES)" -lcublas -lcusolver -lcuda

# Kernel indices are unsigned and bounded by the 32-bit state size the host checks,
# so wrapping arithmetic drops overflow traps the GPU has no use for.
src/elisa_learn/_cuda_kernels.ptx: $(GPU_KERNEL_SOURCES) $(COMPILER_STAMP)
	"$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(CUDA_KERNEL_TARGET) -emit ptx -o "$@" "$<"

src/elisa_learn/_cuda_block_kernels.ptx: $(BLOCK_KERNEL_SOURCES) $(COMPILER_STAMP)
	"$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(CUDA_KERNEL_TARGET) -emit ptx -o "$@" "$<"

# Where ROCm is installed, with HIP and hipBLAS in its lib folder.
ROCM_PATH ?= /opt/rocm
ROCM_LIBRARIES ?= $(ROCM_PATH)/lib
# The AMD GPU the kernels are compiled for, as `rocminfo` names it: the installed one where ROCm can tell.
ROCM_KERNEL_TARGET ?= $(firstword $(shell "$(ROCM_PATH)/bin/offload-arch" 2>/dev/null) gfx1200)
# The linker that turns the kernels into a code object: ROCm's own, else `ld.lld` on the PATH.
ROCM_LINKER ?= $(firstword $(wildcard $(ROCM_PATH)/llvm/bin/ld.lld) ld.lld)

.PHONY: rocm
rocm: src/elisa_learn/_rocm.so src/elisa_learn/_rocm_kernels.hsaco src/elisa_learn/_rocm_block_kernels.hsaco

build/rocm_host.o: src/gpu/rocm.elisa src/gpu/hip_driver.elisa src/gpu/newton/hip_inverse.elisa $(GPU_HOST_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

src/elisa_learn/_rocm.so: build/rocm_host.o
	$(CC) -shared -o "$@" "$<" -L"$(ROCM_LIBRARIES)" -Wl,-rpath,"$(ROCM_LIBRARIES)" -lhipblas -lrocsolver -lrocblas -lamdhip64

src/elisa_learn/_rocm_kernels.hsaco: $(GPU_KERNEL_SOURCES) $(COMPILER_STAMP)
	ELISA_LD_LLD="$(ROCM_LINKER)" "$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(ROCM_KERNEL_TARGET) -emit hsaco -o "$@" "$<"

src/elisa_learn/_rocm_block_kernels.hsaco: $(BLOCK_KERNEL_SOURCES) $(COMPILER_STAMP)
	ELISA_LD_LLD="$(ROCM_LINKER)" "$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(ROCM_KERNEL_TARGET) -emit hsaco -o "$@" "$<"

# Builds the CUDA and ROCm backends for Linux on x86-64 and ARM64 on any machine, to check that they compile where
# they cannot run: the kernels, and each host library linked by zig without the vendor libraries it loads.
ZIG ?= zig
CROSS_TRIPLES := x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu
zig_target = $(subst -unknown-,-,$(1))

.PHONY: cross
cross: build/cross/cuda_kernels.ptx build/cross/cuda_block_kernels.ptx build/cross/rocm_kernels.hsaco build/cross/rocm_block_kernels.hsaco \
	$(foreach triple,$(CROSS_TRIPLES),build/cross/$(triple)/_cuda.so build/cross/$(triple)/_rocm.so)

build/cross/cuda_kernels.ptx: $(GPU_KERNEL_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	"$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(CUDA_KERNEL_TARGET) -emit ptx -o "$@" "$<"

build/cross/cuda_block_kernels.ptx: $(BLOCK_KERNEL_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	"$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(CUDA_KERNEL_TARGET) -emit ptx -o "$@" "$<"

build/cross/rocm_kernels.hsaco: $(GPU_KERNEL_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	ELISA_LD_LLD="$(ROCM_LINKER)" "$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(ROCM_KERNEL_TARGET) -emit hsaco -o "$@" "$<"

build/cross/rocm_block_kernels.hsaco: $(BLOCK_KERNEL_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	ELISA_LD_LLD="$(ROCM_LINKER)" "$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(ROCM_KERNEL_TARGET) -emit hsaco -o "$@" "$<"

build/cross/%/cuda_host.o: src/gpu/cuda.elisa src/gpu/cuda_driver.elisa $(GPU_HOST_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -target-triple $* -emit obj -o "$@" "$<"

build/cross/%/rocm_host.o: src/gpu/rocm.elisa src/gpu/hip_driver.elisa $(GPU_HOST_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -target-triple $* -emit obj -o "$@" "$<"

build/cross/%/_cuda.so: build/cross/%/cuda_host.o
	$(ZIG) cc -target $(call zig_target,$*) -shared -o "$@" "$<"

build/cross/%/_rocm.so: build/cross/%/rocm_host.o
	$(ZIG) cc -target $(call zig_target,$*) -shared -o "$@" "$<"

# Optional FP64 panel training. Override for another LP64 LAPACK provider.
QR_LIBRARIES ?= $(if $(filter Darwin,$(shell uname -s)),-link "-framework Accelerate",-l lapack)
QR_MODULE := src/elisa_learn/ridge_qr$(if $(filter Windows_NT,$(OS)),.pyd,.so)
# The library any language with a C interface can call, and the header the compiler writes for it. Neither needs Python.
LIBRARY_SOURCES := src/interface/elisa_learn.elisa src/estimation/ridge_checkpoint.elisa src/estimation/ridge_learner.elisa src/estimation/square_root_ridge.elisa src/estimation/linear.elisa \
	src/interface/schedules.elisa src/training/schedules.elisa src/interface/evaluation.elisa $(wildcard src/evaluation/*.elisa) src/interface/samples.elisa src/interface/tables.elisa src/interface/sample_sets.elisa src/interface/owned_learners.elisa src/handles/handles.elisa src/checkpoints/words.elisa $(wildcard src/samples/*.elisa) src/estimation/exact_sum.elisa src/objectives/grouping.elisa src/checkpoints/files.elisa \
	src/interface/flag.elisa src/control/cancellation.elisa
# The networks may fuse a product and a sum, as in the module Python loads. The rest must not.
NETWORK_SOURCES := src/interface/elisa_learn_networks.elisa $(wildcard src/networks/*.elisa) $(wildcard src/evaluation/*.elisa) src/checkpoints/files.elisa \
	src/interface/flag.elisa src/interface/devices.elisa src/interface/owned_networks.elisa src/interface/network_settings.elisa src/interface/pass_numbers.elisa src/interface/observed_fits.elisa src/interface/fit_histories.elisa src/interface/owned_learners.elisa src/handles/handles.elisa src/checkpoints/words.elisa src/interface/learner_fits.elisa src/control/cancellation.elisa src/objectives/grouping.elisa \
	$(filter-out src/cpu.elisa src/python_buffer.elisa src/python_signals.elisa,$(wildcard src/*.elisa)) \
	src/interface/capacity.elisa src/interface/neurons.elisa $(patsubst %,src/plasticity/%.elisa,capacity picking neurons neuron_layers) src/estimation/linear.elisa src/estimation/progress.elisa src/checkpoints/doubles.elisa \
	src/matrices/system_library.elisa src/matrices/products.elisa src/matrices/matrices.elisa src/matrices/rows.elisa \
	src/interface/blocks.elisa src/interface/processor.elisa src/interface/live_blocks.elisa src/interface/device_networks.elisa src/interface/device_trials.elisa src/interface/lent_copies.elisa src/interface/network_trials.elisa src/interface/device_fits.elisa $(wildcard src/blocks/*.elisa) src/matrices/curvature.elisa src/matrices/double_products.elisa \
	src/matrices/newton_blocks.elisa src/matrices/pivoted.elisa \
	$(wildcard src/gpu/*.elisa src/gpu/blocks/*.elisa src/gpu/newton/*.elisa)
# The policies step networks, and fuse as they do.
POLICY_SOURCES := src/interface/elisa_learn_policies.elisa $(wildcard src/reward/*.elisa) $(wildcard src/credit/*.elisa) \
	src/interface/rollouts.elisa src/interface/device_rollouts.elisa src/interface/heard_environment.elisa src/interface/actors.elisa src/interface/critic_sets.elisa src/interface/quantiles.elisa src/objectives/quantiles.elisa src/objectives/signals.elisa \
	src/exploration/random_numbers.elisa src/plasticity/parameters.elisa src/objectives/outcomes.elisa \
	src/interface/owned_learners.elisa src/checkpoints/words.elisa src/handles/handles.elisa src/samples/labels.elisa $(NETWORK_SOURCES)
CREDIT_SOURCES := src/interface/elisa_learn_credit.elisa $(patsubst %,src/interface/%.elisa,protection device_signals teaching neuron_paces trace_reaches guards growths gatings importances signal_statuses owned_learners) src/handles/handles.elisa \
	$(wildcard src/checkpoints/*.elisa) $(patsubst %,src/plasticity/%.elisa,neurons neuron_layers neuron_learning neuron_checkpoints guarded_steps guard_checkpoint adaptive_capacity capacity_checkpoint capacity picking gate_learning gate_checkpoints importance_learning importance_checkpoint) \
	$(patsubst %,src/plasticity/%.elisa,parameters importance rehearsal feature_gates) $(wildcard src/credit/*.elisa) $(wildcard src/objectives/*.elisa) \
	$(NETWORK_SOURCES)
# Exploration fuses as the module Python loads does.
EXPLORATION_SOURCES := src/interface/elisa_learn_exploration.elisa src/interface/bandits.elisa src/interface/curiosity.elisa \
	$(patsubst %,src/interface/%.elisa,contextual_learners horizons owned_learners tuners) src/samples/labels.elisa $(wildcard src/exploration/*.elisa) $(wildcard src/checkpoints/*.elisa) \
	src/handles/handles.elisa $(patsubst %,src/plasticity/%.elisa,contextual_plasticity learning_on_checkpoints rehearsal rehearsal_store) \
	src/prediction/key_tables.elisa src/matrices/rows.elisa src/noise.elisa \
	$(patsubst %,src/estimation/%.elisa,bandits beliefs kalman linear progress)
ESTIMATION_SOURCES := src/interface/elisa_learn_estimation.elisa src/interface/watching.elisa src/interface/following.elisa \
	src/interface/tracking.elisa $(patsubst %,src/estimation/%.elisa,averages belief_checkpoints beliefs calibration estimate_checkpoints kalman least_squares linear pooling situation_filter situations track watching) \
	src/checkpoints/doubles.elisa src/checkpoints/files.elisa
MIXTURE_SOURCES := src/interface/elisa_learn_mixtures.elisa src/interface/expert_networks.elisa src/interface/specialists.elisa \
	$(patsubst %,src/interface/%.elisa,turns teams actor_teams) $(wildcard src/reward/*.elisa) src/handles/handles.elisa \
	$(wildcard src/experts/*.elisa) $(wildcard src/experts/mixtures/*.elisa) $(wildcard src/checkpoints/*.elisa) $(wildcard src/credit/*.elisa) \
	src/estimation/linear.elisa src/estimation/progress.elisa src/exploration/random_numbers.elisa src/objectives/outcomes.elisa \
	$(NETWORK_SOURCES)
OBJECTIVE_SOURCES := src/interface/elisa_learn_objectives.elisa src/interface/objective_tables.elisa $(filter-out src/cpu.elisa src/python_%,$(wildcard src/*.elisa)) \
	$(wildcard src/objectives/*.elisa) $(wildcard src/credit/*.elisa) $(wildcard src/matrices/*.elisa)
# The predictions step networks too, and their corrections fuse as in the module Python loads.
PREDICTION_SOURCES := src/interface/elisa_learn_predictions.elisa src/interface/successors.elisa src/interface/corrections.elisa \
	$(patsubst %,src/interface/%.elisa,searches successor_predictors successor_search listener contexts context_filters worlds plans world_plans planners goals lent_views hierarchies adapters fitted_contexts owned_learners contingencies outcomes device_replays) $(wildcard src/prediction/*.elisa) $(wildcard src/hierarchy/*.elisa) $(wildcard src/credit/*.elisa) $(patsubst %,src/plasticity/%.elisa,context_adapters fitted_contexts context_checkpoint) $(wildcard src/checkpoints/*.elisa) src/handles/handles.elisa src/objectives/outcomes.elisa \
	$(patsubst %,src/estimation/%.elisa,beliefs distances exact_sum linear planning square_root_ridge) \
	$(patsubst %,src/reward/%.elisa,actor_batch actor_credit hidden_credit) src/exploration/random_numbers.elisa $(NETWORK_SOURCES)
LIBRARY_OBJECTS := build/elisa_learn.o build/elisa_learn_networks.o build/elisa_learn_policies.o build/elisa_learn_credit.o build/elisa_learn_exploration.o build/elisa_learn_estimation.o build/elisa_learn_mixtures.o build/elisa_learn_predictions.o build/elisa_learn_objectives.o
LIBRARY_HEADERS := build/elisa_learn.h build/elisa_learn_networks.h build/elisa_learn_policies.h build/elisa_learn_credit.h build/elisa_learn_exploration.h build/elisa_learn_estimation.h \
	build/elisa_learn_mixtures.h build/elisa_learn_predictions.h build/elisa_learn_objectives.h
# What a program that holds the library links besides it: a Mac's own library takes the large matrix products.
SYSTEM_LIBRARIES := -lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)
LIBRARY := src/elisa_learn/_library$(if $(filter Windows_NT,$(OS)),.dll,$(if $(filter Darwin,$(shell uname -s 2>/dev/null)),.dylib,.so))

# Lists the libraries a program needs.
LINKED := $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),otool -L,ldd)

.PHONY: library test-library test-without-python
library: $(LIBRARY) build/libelisa_learn.a $(LIBRARY_HEADERS)

build/elisa_learn.o: $(LIBRARY_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit obj -o "$@" "$<"

build/elisa_learn_networks.o: $(NETWORK_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_policies.o: $(POLICY_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_credit.o: $(CREDIT_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_exploration.o: $(EXPLORATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_exploration.h: $(EXPLORATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_estimation.o: $(ESTIMATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_estimation.h: $(ESTIMATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_mixtures.o: $(MIXTURE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_mixtures.h: $(MIXTURE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_predictions.o: $(PREDICTION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_predictions.h: $(PREDICTION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_objectives.o: $(OBJECTIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

build/elisa_learn_objectives.h: $(OBJECTIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_policies.h: $(POLICY_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_credit.h: $(CREDIT_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn.h: $(LIBRARY_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/elisa_learn_networks.h: $(NETWORK_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" "$<"

build/libelisa_learn.a: $(LIBRARY_OBJECTS)
	$(AR) rcs "$@" $^

$(LIBRARY): $(LIBRARY_OBJECTS)
	$(CC) -shared -o "$@" $^ $(SYSTEM_LIBRARIES)

build/%_consumer: tests/interface/%_consumer.c build/libelisa_learn.a $(LIBRARY_HEADERS)
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -o "$@" "$<" build/libelisa_learn.a $(SYSTEM_LIBRARIES)

build/ridge_direct: tests/interface/ridge_direct.elisa $(LIBRARY_SOURCES) $(COMPILER_STAMP)
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit exe -o "$@" "$<"

LIBRARY_TESTS := build/ridge_direct \
	build/ridge_consumer \
	build/schedule_consumer \
	build/evaluation_consumer \
	build/sample_consumer \
	build/table_consumer \
	build/sample_set_consumer \
	build/critic_set_consumer \
	build/network_consumer \
	build/owned_network_consumer \
	build/observed_fit_consumer \
	build/fit_history_consumer \
	build/block_consumer \
	build/device_fit_consumer \
	build/device_network_consumer \
	build/credit_consumer \
	build/objective_consumer \
	build/protection_consumer \
	build/policy_consumer \
	build/actor_consumer \
	build/quantile_consumer \
	build/rollout_consumer \
	build/exploration_consumer \
	build/estimation_consumer \
	build/mixture_consumer \
	build/expert_consumer \
	build/turn_consumer \
	build/prediction_consumer \
	build/successor_predictor_consumer \
	build/device_replay_consumer \
	build/correction_consumer \
	build/search_consumer \
	build/context_consumer \
	build/processor_consumer \
	build/world_consumer \
	build/planner_consumer \
	build/hierarchy_consumer \
	build/neuron_consumer \
	build/adapter_consumer \
	build/contingency_consumer \
	build/outcome_consumer
# The GPU backend built here, if any, and its folder: the C callers train on it too.
BUILT_GPU = $(patsubst %,% src/elisa_learn,$(firstword $(foreach gpu,metal cuda rocm,$(if $(wildcard src/elisa_learn/_$(gpu).dylib src/elisa_learn/_$(gpu).so),$(gpu)))))
# The Elisa and C callers need no Python: `make test-library PYTHON=` tests them alone. The last line compares
# the Python binding with both.
test-library: library $(LIBRARY_TESTS)
	rm -rf build/library_test && mkdir -p build/library_test
	./build/ridge_direct build/library_test/direct_half build/library_test/direct
	./build/ridge_consumer build/library_test/consumer_half build/library_test/consumer
	./build/schedule_consumer
	./build/evaluation_consumer
	./build/sample_consumer
	./build/table_consumer build/library_test/flowers.csv
	./build/sample_set_consumer
	./build/critic_set_consumer
	./build/network_consumer build/library_test/network
	./build/owned_network_consumer
	./build/observed_fit_consumer build/library_test/best build/library_test/fit
	./build/fit_history_consumer build/library_test/fit_part build/library_test/history
	./build/block_consumer build/library_test/block $(BUILT_GPU)
	./build/device_fit_consumer $(BUILT_GPU)
	./build/device_network_consumer $(BUILT_GPU) build/library_test/training
	./build/credit_consumer $(BUILT_GPU)
	./build/objective_consumer
	./build/protection_consumer
	./build/policy_consumer build/library_test/policy
	./build/actor_consumer build/library_test/actor
	./build/quantile_consumer
	./build/rollout_consumer build/library_test/acting build/library_test/rollout $(BUILT_GPU)
	./build/exploration_consumer build/library_test/exploration
	./build/estimation_consumer
	./build/mixture_consumer build/library_test/mixture
	./build/expert_consumer
	./build/turn_consumer
	./build/prediction_consumer build/library_test/prediction
	./build/successor_predictor_consumer build/library_test/successor_predictor
	./build/device_replay_consumer $(BUILT_GPU)
	./build/correction_consumer build/library_test/correction
	./build/search_consumer
	./build/context_consumer
	./build/processor_consumer
	./build/world_consumer build/library_test/world
	./build/planner_consumer
	./build/hierarchy_consumer build/library_test/hierarchy build/library_test/capacity
	./build/neuron_consumer build/library_test/reach
	./build/adapter_consumer
	./build/contingency_consumer
	./build/outcome_consumer
	cmp build/library_test/direct_half build/library_test/consumer_half
	cmp build/library_test/direct build/library_test/consumer
	for file in "$(LIBRARY)" $(LIBRARY_TESTS); do \
		$(LINKED) "$$file" > build/library_test/linked || exit 1; \
		if grep -i 'libpython\|Python\.framework' build/library_test/linked; then echo "$$file needs Python" >&2; exit 1; fi; \
	done
	if [ -n "$(PYTHON)" ]; then PYTHONPATH=src "$(PYTHON)" -m unittest discover -s tests/interface -v; fi

# Builds the library anew and tests its Elisa and C callers while Python can neither start nor load, after a check
# that the script which withholds Python stops programs that use it. The compiler's launcher would use Python to
# check that it is up to date, and is told not to.
test-without-python:
	scripts/without_python.sh --self-test
	ELISA_ALLOW_STALE_STAGE1=1 scripts/without_python.sh $(MAKE) --always-make test-library PYTHON=

# Debian and Ubuntu, as root: the same tests in a root folder that holds no Python at all. The first target also builds
# there, with the compiler installed in COMPILER, and so shows what building needs. The second runs what was built
# outside, in a root folder without any compiler, and so shows what running needs.
COMPILER ?= $(HOME)/.elisac
.PHONY: python-free-build python-free-run
python-free-build:
	scripts/python_free_root.sh "$(COMPILER)" . -- make -j4 test-library PYTHON=

python-free-run:
	$(MAKE) test-library PYTHON=
	scripts/python_free_root.sh none . -- make test-library PYTHON=

.PHONY: ridge-qr test-ridge-qr
ridge-qr: $(QR_MODULE)

$(QR_MODULE): src/matrices/ridge_qr.elisa src/matrices/ridge_clock.elisa src/estimation/square_root_ridge.elisa src/estimation/linear.elisa $(COMPILER_STAMP)
	mkdir -p build
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit pymodule-so $(QR_LIBRARIES) -o "build/$(@F)" "$<"
	cp "build/$(@F)" "$@"

test-ridge-qr: ridge-qr $(CPU_MODULE)
	PYTHONPATH=src "$(PYTHON)" -m unittest discover -s tests/estimation -p test_ridge_qr.py

# CUDA panel QR is independent of the neural training PTX modules.
CUDA_RIDGE_SOURCES := src/matrices/ridge_cuda.elisa src/matrices/ridge_clock.elisa src/gpu/cuda_driver.elisa src/estimation/square_root_ridge.elisa src/estimation/linear.elisa
.PHONY: ridge-cuda cross-ridge-cuda test-ridge-cuda
ridge-cuda: src/elisa_learn/ridge_cuda.so

src/elisa_learn/ridge_cuda.so: $(CUDA_RIDGE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -emit pymodule-so -link "-L$(CUDA_LIBRARIES)" -l cusolver -l cublas -l cuda -o "build/$(@F)" "$<"
	cp "build/$(@F)" "$@"

cross-ridge-cuda: $(foreach triple,$(CROSS_TRIPLES),build/cross/$(triple)/ridge_cuda.o)

build/cross/%/ridge_cuda.o: $(CUDA_RIDGE_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -target-triple $* -emit obj -o "$@" "$<"

test-ridge-cuda: ridge-cuda $(CPU_MODULE)
	PYTHONPATH=src ELISA_TEST_DEVICE=cuda "$(PYTHON)" -m unittest discover -s tests/estimation -p test_ridge_qr.py
