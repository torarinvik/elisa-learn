// The Metal kernels: each runs one slot of a chunk's schedule with the work `training.h` defines.

// Each function below runs one thread of a segment. A segment covers every network of the
// population: a thread's index counts through the first network's elements, then the
// second's, and so on.

// A forward segment's threads per network: one per output for each group of samples.
static inline unsigned int forward_threads(PopulationDispatch every) {
    const unsigned int size = group_size(every.strides.count, every.call.batch, every.call.layer.outputs);
    return groups_of(every.call.batch, size) * every.call.layer.outputs;
}

// A feedback segment's threads per network: one per input for each group of samples.
static inline unsigned int feedback_threads(PopulationDispatch every) {
    const unsigned int size = group_size(every.strides.count, every.call.batch, every.call.layer.inputs);
    return groups_of(every.call.batch, size) * every.call.layer.inputs;
}

// A learning segment's threads per network: one per input for each group of outputs, then one
// per bias.
static inline unsigned int learning_threads(PopulationDispatch every) {
    const LayerLayout layer = every.call.layer;
    return groups_of(layer.outputs, group_size(every.strides.count, layer.outputs, layer.inputs)) * layer.inputs
           + layer.outputs;
}

static inline void forward_thread(device float *state, device float *chunk,
                                  PopulationDispatch every, unsigned int index) {
    const unsigned int count = forward_threads(every);
    const Dispatch call = for_network(every, index / count);
    switch (group_size(every.strides.count, call.batch, call.layer.outputs)) {
    case 16u: forward_samples<16u>(state, chunk, call, index % count); break;
    case 8u: forward_samples<8u>(state, chunk, call, index % count); break;
    case 4u: forward_samples<4u>(state, chunk, call, index % count); break;
    default: forward_samples<1u>(state, chunk, call, index % count);
    }
}

static inline void settle_thread(device float *state, device float *chunk,
                                 PopulationDispatch every, unsigned int index) {
    const unsigned int count = every.call.batch;
    settle_sample(state, chunk, for_network(every, index / count), index % count);
}

static inline void feedback_thread(device float *state, PopulationDispatch every, unsigned int index) {
    const unsigned int count = feedback_threads(every);
    const Dispatch call = for_network(every, index / count);
    switch (group_size(every.strides.count, call.batch, call.layer.inputs)) {
    case 16u: feedback_samples<16u>(state, call, index % count); break;
    case 8u: feedback_samples<8u>(state, call, index % count); break;
    case 4u: feedback_samples<4u>(state, call, index % count); break;
    default: feedback_samples<1u>(state, call, index % count);
    }
}

static inline void learn_thread(device float *state, device float *chunk,
                                PopulationDispatch every, unsigned int index) {
    const unsigned int count = learning_threads(every);
    const Dispatch call = for_network(every, index / count);
    switch (group_size(every.strides.count, call.layer.outputs, call.layer.inputs)) {
    case 16u: learn_outputs<16u>(state, chunk, call, index % count); break;
    case 8u: learn_outputs<8u>(state, chunk, call, index % count); break;
    case 4u: learn_outputs<4u>(state, chunk, call, index % count); break;
    default: learn_outputs<1u>(state, chunk, call, index % count);
    }
}

static inline void learn_backward_thread(device float *state, PopulationDispatch every,
                                         unsigned int index) {
    const unsigned int count = every.call.layer.inputs * every.call.layer.outputs;
    learn_backward_element(state, for_network(every, index / count), index % count);
}

// A thread of a segment that learns time constants moves one output neuron's.
static inline void learn_time_thread(device float *state, PopulationDispatch every, unsigned int index) {
    const unsigned int count = every.call.layer.outputs;
    learn_time_element(state, for_network(every, index / count), index % count);
}

// Thread `network` sums that network's values.
static inline void reduce_thread(device float *chunk, LossReduction call, unsigned int network) {
    const float total = add_in_order(0, chunk, call.squares + network * call.square_stride, call.count, 1u);
    chunk[call.loss + network * call.loss_stride] = total / (float(call.count) * float(call.steps));
}

static inline void run_thread(device float *state, device float *chunk, unsigned int kind,
                              PopulationDispatch every, LossReduction reduction, unsigned int index) {
    if (kind == REDUCE_WORK) reduce_thread(chunk, reduction, index);
    else if (kind == FORWARD_WORK) forward_thread(state, chunk, every, index);
    else if (kind == SETTLE_WORK) settle_thread(state, chunk, every, index);
    else if (kind == FEEDBACK_WORK) feedback_thread(state, every, index);
    else if (kind == LEARN_WORK) learn_thread(state, chunk, every, index);
    else if (kind == LEARN_TIME_WORK) learn_time_thread(state, every, index);
    else learn_backward_thread(state, every, index);
}

// Runs one slot of the schedule: segments that share no memory one of them writes. The
// slot's threads are dealt to its segments in turn.
kernel void mixed(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],
                  constant Slot &slot [[buffer(2)]],
                  const device Segment *segments [[buffer(3)]],
                  unsigned int index [[thread_position_in_grid]]) {
    unsigned int remaining = index;
    for (unsigned int position = slot.first; position < slot.first + slot.count; ++position) {
        const unsigned int threads = segments[position].threads;
        if (remaining < threads) {
            run_thread(state, chunk, segments[position].kind, segments[position].every,
                       segments[position].reduction, remaining);
            return;
        }
        remaining -= threads;
    }
}

// A kernel for a slot with one segment, whose settings reach it as `every`. `work` runs one
// thread, where the segment has that many.
#define SINGLE_SEGMENT_KERNEL(name, threads, work)                                               \
    kernel void name(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],       \
                     constant PopulationDispatch &every [[buffer(2)]],                           \
                     unsigned int index [[thread_position_in_grid]]) {                           \
        if (index < every.strides.count * (threads)) work;                                       \
    }

SINGLE_SEGMENT_KERNEL(forward, forward_threads(every), forward_thread(state, chunk, every, index))
SINGLE_SEGMENT_KERNEL(feedback, feedback_threads(every), feedback_thread(state, every, index))
SINGLE_SEGMENT_KERNEL(learn, learning_threads(every), learn_thread(state, chunk, every, index))
SINGLE_SEGMENT_KERNEL(settle, every.call.batch, settle_thread(state, chunk, every, index))
SINGLE_SEGMENT_KERNEL(learn_backward, every.call.layer.inputs * every.call.layer.outputs,
                      learn_backward_thread(state, every, index))
SINGLE_SEGMENT_KERNEL(learn_time, every.call.layer.outputs, learn_time_thread(state, every, index))

// The samples each threadgroup of a sweep takes: as many as give each neuron of the slot's widest
// layer a thread of SWEEP_THREADS, and at least one. The host reckons the same.
static inline unsigned int sweep_samples(Slot slot, const device Segment *segments) {
    unsigned int widest = 1;
    for (unsigned int position = slot.first; position < slot.first + slot.count; ++position) {
        const LayerLayout layer = segments[position].every.call.layer;
        widest = max(widest, max(layer.inputs, layer.outputs));
    }
    return max(1u, SWEEP_THREADS / widest);
}

// Runs a sweep: the slot's segments are one step's layers in order. Threadgroup `group` advances
// a few samples of one network through every layer, its lanes sharing out each layer's outputs
// and then its inputs, and meets at a barrier before the next piece reads what the last wrote.
// A sample's neurons need nothing of another sample's, so the threadgroups never wait on each
// other, and every sum is the one a layer's own segment adds.
kernel void sweep(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],
                  constant Slot &slot [[buffer(2)]],
                  const device Segment *segments [[buffer(3)]],
                  unsigned int group [[threadgroup_position_in_grid]],
                  unsigned int lane [[thread_position_in_threadgroup]],
                  unsigned int width [[threads_per_threadgroup]]) {
    const unsigned int batch = segments[slot.first].every.call.batch;
    const unsigned int samples = sweep_samples(slot, segments);
    const unsigned int runs = groups_of(batch, samples);
    const unsigned int network = group / runs;
    const unsigned int first = group % runs * samples;
    const unsigned int length = group_length(first, samples, batch);
    for (unsigned int position = slot.first; position < slot.first + slot.count; ++position) {
        const Dispatch call = for_network(segments[position].every, network);
        const unsigned int outputs = call.layer.outputs;
        for (unsigned int element = lane; element < length * outputs; element += width)
            forward_samples<1u>(state, chunk, call, (first + element / outputs) * outputs + element % outputs);
        threadgroup_barrier(mem_flags::mem_device);
        if (call.layer.activation == SOFTMAX) {
            for (unsigned int item = lane; item < length; item += width)
                settle_sample(state, chunk, call, first + item);
            threadgroup_barrier(mem_flags::mem_device);
        }
        if (segments[position].kind == SWEEP_WORK) {
            const unsigned int inputs = call.layer.inputs;
            for (unsigned int element = lane; element < length * inputs; element += width)
                feedback_samples<1u>(state, call, (first + element / inputs) * inputs + element % inputs);
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}

// The kernel for a slot whose one segment sums. Thread `network` sums that network's values.
kernel void reduce_loss(device float *chunk [[buffer(1)]], constant LossReduction &call [[buffer(2)]],
                        unsigned int network [[thread_position_in_grid]]) {
    reduce_thread(chunk, call, network);
}
