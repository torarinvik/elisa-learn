// The work of Metal training, per neuron, sample and weight, which the kernels in `kernels.h` run.
#include <metal_stdlib>
using namespace metal;

// `every`'s call, which describes the first network, moved to network `network`.
static inline unsigned int moved(unsigned int part, unsigned int offset) {
    return part != ABSENT ? part + offset : ABSENT;
}

static inline Dispatch for_network(PopulationDispatch every, unsigned int network) {
    Dispatch call = every.call;
    if (network == 0) return call;
    const unsigned int offset = network * every.strides.state;
    call.layer.weights += offset;
    call.layer.bias += offset;
    call.layer.soma += offset;
    call.layer.error_state += offset;
    call.layer.rates += offset;
    call.layer.errors += offset;
    call.layer.feedback += offset;
    call.layer.time.tau_m = moved(call.layer.time.tau_m, offset);
    call.layer.time.tau_r = moved(call.layer.time.tau_r, offset);
    call.layer.time.traces = moved(call.layer.time.traces, offset);
    call.layer.time.moments = moved(call.layer.time.moments, offset);
    call.layer.backward = moved(call.layer.backward, offset);
    call.layer.error_slope = moved(call.layer.error_slope, offset);
    call.layer.corrected_m = moved(call.layer.corrected_m, offset);
    call.layer.corrected_r = moved(call.layer.corrected_r, offset);
    call.layer.pull = moved(call.layer.pull, offset);
    call.layer.alignment.aligned = moved(call.layer.alignment.aligned, offset);
    call.layer.alignment.rate_change = moved(call.layer.alignment.rate_change, offset);
    call.layer.alignment.input_noise = moved(call.layer.alignment.input_noise, offset);
    call.layer.descent.velocity = moved(call.layer.descent.velocity, offset);
    call.layer.descent.second_moment = moved(call.layer.descent.second_moment, offset);
    call.input += network * every.strides.input;
    call.signal += network * every.strides.signal;
    call.squares += network * every.strides.squares;
    call.capture += network * every.strides.capture;
    return call;
}

static inline float rate_of(unsigned int activation, float potential) {
    if (activation == HYPERBOLIC_TANGENT) return tanh(potential);
    if (activation == LOGISTIC) return 1.0f / (1.0f + exp(-potential));
    if (activation == RECTIFIER) return potential > 0.0f ? potential : 0.0f;
    if (activation == LEAKY_RECTIFIER) return potential > 0.0f ? potential : LEAK * potential;
    if (activation == EXPONENTIAL_LINEAR) return potential > 0.0f ? potential : exp(potential) - 1.0f;
    // e is only raised to a nonpositive power, which cannot overflow.
    if (activation == SOFTPLUS) return fmax(potential, 0.0f) + log(1.0f + exp(-fabs(potential)));
    return potential;
}

// The slope of the activation at a neuron, found from its rate. A softmax layer is trained
// on the difference between target and rate, which already is its gradient, so its slope is one.
static inline float slope_of(unsigned int activation, float rate) {
    if (activation == HYPERBOLIC_TANGENT) return 1.0f - rate * rate;
    if (activation == LOGISTIC) return rate * (1.0f - rate);
    if (activation == RECTIFIER) return rate > 0.0f ? 1.0f : 0.0f;
    if (activation == LEAKY_RECTIFIER) return rate > 0.0f ? 1.0f : LEAK;
    if (activation == EXPONENTIAL_LINEAR) return rate > 0.0f ? 1.0f : rate + 1.0f;
    if (activation == SOFTPLUS) return 1.0f - exp(-rate);
    return 1.0f;
}

// A neuron's own time constant, or the call's where the layer names none.
static inline float time_of(const device float *state, unsigned int per_neuron,
                            unsigned int output, float shared) {
    return per_neuron != ABSENT ? state[per_neuron + output] : shared;
}

static inline bool learns_backward(Dispatch call) {
    return call.layer.backward != ABSENT && call.eta_backward != 0.0f;
}

// Phaseless Alignment Learning: whether the backward weights learn against the aligned weights
// instead of the forward weights, and whether the aligned weights learn, which needs noisy inputs.
static inline bool reads_aligned(Dispatch call) {
    return call.layer.backward != ABSENT && call.alignment.scale != 0.0f;
}

static inline bool learns_aligned(Dispatch call) {
    return reads_aligned(call) && call.alignment.rate != 0.0f && !call.external_input;
}

// The hash `noise.elisa` draws noise with: a bijective mix of 32 bits.
static inline unsigned int mix_bits(unsigned int value) {
    value = (value ^ (value >> 16)) * 0x7FEB352Du;
    value = (value ^ (value >> 15)) * 0x846CA68Bu;
    return value ^ (value >> 16);
}

// The noise of element `index` of stream `key`: an odd count below 2^24 in size, scaled.
static inline float noise_value(unsigned int key, unsigned int index, float scale) {
    const unsigned int bits = mix_bits(key ^ mix_bits(index + 0x9E3779B9u));
    return float(int((bits >> 7) | 1u) - 16777216) * scale;
}

// Which run of a layer's time traces holds what: the membrane trace, the prospective potential's
// sensitivities to each time constant, and the error times each. Adam's decays of the averages of
// a time constant's gradient and of its square, and what it adds to the root of the second.
#define MEMBRANE_TRACE 0u
#define MEMBRANE_SENSITIVITY 1u
#define PROSPECTIVE_SENSITIVITY 2u
#define MEMBRANE_CREDIT 3u
#define PROSPECTIVE_CREDIT 4u
#define TIME_FIRST_DECAY 0.9f
#define TIME_SECOND_DECAY 0.999f
#define TIME_EPSILON 1e-8f
// The longest time constant, in steps: 2^23, past which a step moves a membrane potential by less
// than an f32 resolves.
#define LONGEST_TIME_IN_STEPS 8388608.0f

static inline bool learns_time(LayerLayout layer) {
    return layer.time.traces != ABSENT && layer.time.rate != 0.0f;
}

// Where run `part` of the layer's time traces starts.
static inline unsigned int time_part(Dispatch call, unsigned int part) {
    return call.layer.time.traces + part * call.batch * call.layer.outputs;
}

// Credits a neuron with its error times each sensitivity noted last.
static inline void credit_time(device float *state, Dispatch call, unsigned int index, float neuron_error) {
    state[time_part(call, MEMBRANE_CREDIT) + index] = neuron_error * state[time_part(call, MEMBRANE_SENSITIVITY) + index];
    state[time_part(call, PROSPECTIVE_CREDIT) + index] = neuron_error * state[time_part(call, PROSPECTIVE_SENSITIVITY) + index];
}

// Notes, before a neuron advances toward `drive`, how its prospective potential moves with each
// time constant at this step, and moves its membrane trace on. A layer driven by error signals
// first credits the neuron with the error its signal gives, paired with the sensitivities of the
// step before, which the signal refers to.
static inline void note_time(device float *state, const device float *chunk, Dispatch call,
                             unsigned int index, float drive, float earlier_rate) {
    if (!call.supervised) {
        const device float *signals = call.external_signal ? chunk : state;
        credit_time(state, call, index, slope_of(call.layer.activation, earlier_rate) * signals[call.signal + index]);
    }
    const unsigned int output = index % call.layer.outputs;
    const float tau_m = state[call.layer.time.tau_m + output];
    const float slope = (drive - state[call.layer.soma + index]) / tau_m;
    const float trace = state[time_part(call, MEMBRANE_TRACE) + index];
    state[time_part(call, MEMBRANE_SENSITIVITY) + index] = trace - state[call.layer.time.tau_r + output] * (trace + slope) / tau_m;
    state[time_part(call, PROSPECTIVE_SENSITIVITY) + index] = slope;
    state[time_part(call, MEMBRANE_TRACE) + index] = trace - call.dt * (trace + slope) / tau_m;
}

// Moves one error potential toward `instantaneous`. Where the backward weights learn, first
// records the potential with its second difference scaled out by each time constant. A layer
// trained on targets that learns its time constants credits the neuron with `instantaneous`,
// which refers to this step.
static inline void advance_error(device float *state, Dispatch call, unsigned int index,
                                 float instantaneous) {
    if (call.supervised && learns_time(call.layer)) credit_time(state, call, index, instantaneous);
    const LayerLayout layer = call.layer;
    const unsigned int output = index % layer.outputs;
    const float tau_m = time_of(state, layer.time.tau_m, output, call.tau_m);
    const float tau_r = time_of(state, layer.time.tau_r, output, call.tau_r);
    const float error = state[layer.error_state + index];
    const float slope = (instantaneous - error) / tau_r;
    if (learns_backward(call)) {
        const float curvature = (slope - state[layer.error_slope + index]) / call.dt;
        state[layer.corrected_m + index] = error - tau_m * tau_m * curvature;
        state[layer.corrected_r + index] = error - tau_r * tau_r * curvature;
        state[layer.error_slope + index] = slope;
    }
    state[layer.error_state + index] = error + call.dt * slope;
    state[layer.errors + index] = error + tau_m * slope;
}

// Moves one neuron's error from its rate and incoming signal, and records the rate.
// `slope_rate` is the rate the activation's slope is taken at. Returns the squared
// distance from the target, or zero for a layer driven by error signals.
static inline float advance_signal(device float *state, device float *chunk, Dispatch call,
                                   unsigned int index, float rate, float slope_rate) {
    const device float *signals = call.external_signal ? chunk : state;
    float signal = signals[call.signal + index];
    float square = 0;
    if (call.supervised) {
        signal -= rate;
        square = signal * signal;
    }
    advance_error(state, call, index, slope_of(call.layer.activation, slope_rate) * signal);
    if (call.recording) chunk[call.capture + index] = rate;
    return square;
}

// Advances one neuron's soma and error traces from its summed input, joined by its noise where
// the layer's neurons receive noise. A layer driven by error signals takes its slope from the
// rate of the step before; one trained on targets, from its new rate. A softmax layer only
// stores its potential, for `settle` to finish.
static inline float advance_neuron(device float *state, device float *chunk,
                             Dispatch call, unsigned int index, float input) {
    const LayerLayout layer = call.layer;
    const unsigned int output = index % layer.outputs;
    const float tau_m = time_of(state, layer.time.tau_m, output, call.tau_m);
    const float tau_r = time_of(state, layer.time.tau_r, output, call.tau_r);
    const float drive = call.alignment.noisy
        ? input + noise_value(call.alignment.key, index, call.alignment.scale) : input;
    const float earlier_rate = state[layer.rates + index];
    if (learns_time(layer)) note_time(state, chunk, call, index, drive, earlier_rate);
    const float soma = state[layer.soma + index];
    const float membrane_slope = (drive - soma) / tau_m;
    const float potential = soma + tau_r * membrane_slope;
    state[layer.soma + index] = soma + call.dt * membrane_slope;
    if (layer.activation == SOFTMAX) {
        state[layer.rates + index] = potential;
        if (learns_aligned(call)) state[layer.alignment.rate_change + index] = earlier_rate;
        return 0;
    }
    const float rate = rate_of(layer.activation, potential);
    state[layer.rates + index] = rate;
    if (learns_aligned(call)) state[layer.alignment.rate_change + index] = rate - earlier_rate;
    return advance_signal(state, chunk, call, index, rate, call.supervised ? rate : earlier_rate);
}

// The size of the groups a segment's threads take, where each of its `networks` networks has
// `items` to group and `others` for each of them.
static inline unsigned int group_size(unsigned int networks, unsigned int items, unsigned int others) {
    const ulong elements = ulong(networks) * items * others;
    unsigned int size = LARGEST_GROUP;
    while (size > 1u && elements < ulong(size) * THREADS_TO_KEEP) size /= 2u;
    return size < 4u ? 1u : size;
}

// How many groups of `size` cover `count` items, the last group perhaps short.
static inline unsigned int groups_of(unsigned int count, unsigned int size) {
    return (count + size - 1) / size;
}

// How many of a group of `size` items starting at `first` lie below `count`.
static inline unsigned int group_length(unsigned int first, unsigned int size, unsigned int count) {
    return min(size, count - first);
}

// Item `item` of a group of `length`, where an item past the end stands in for the first. A
// stand-in's sum is never stored.
static inline unsigned int within_group(unsigned int first, unsigned int item, unsigned int length) {
    return first + (item < length ? item : 0);
}

// The four values from `values[at]` on, which need only the alignment of one value.
static inline float4 four_at(const device float *values, unsigned int at) {
    return float4(*(const device packed_float4 *)(values + at));
}

// How many values a thread's lone sum loads before it adds any, so that the loads wait on
// memory together rather than one after another.
#define LOADS_AHEAD 16u

// Adds the `count` values `stride` apart from `values[first]` on to `total`, in order.
static inline float add_in_order(float total, const device float *values, unsigned int first,
                                 unsigned int count, unsigned int stride) {
    const unsigned int whole = count / LOADS_AHEAD * LOADS_AHEAD;
    for (unsigned int index = 0; index < whole; index += LOADS_AHEAD) {
        float loaded[LOADS_AHEAD];
        for (unsigned int step = 0; step < LOADS_AHEAD; ++step)
            loaded[step] = values[first + (index + step) * stride];
        for (unsigned int step = 0; step < LOADS_AHEAD; ++step)
            total += loaded[step];
    }
    for (unsigned int index = whole; index < count; ++index)
        total += values[first + index * stride];
    return total;
}

// Adds the four products of `weight` and `value` to `total` in order.
static inline float add_four(float total, float4 weight, float4 value) {
    total += weight.x * value.x;
    total += weight.y * value.y;
    total += weight.z * value.z;
    total += weight.w * value.w;
    return total;
}

// Element `index` is one output of the layer for one group of samples. Each drive adds its
// products in input order, as it would alone, four inputs to a load.
template <unsigned int Size>
static inline void forward_samples(device float *state, device float *chunk,
                                   Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int output = index % layer.outputs;
    const unsigned int first = index / layer.outputs * Size;
    const unsigned int length = group_length(first, Size, call.batch);
    const device float *inputs = call.external_input ? chunk : state;
    const unsigned int weights = layer.weights + output * layer.inputs;
    float drives[Size];
    unsigned int rows[Size];
    for (unsigned int item = 0; item < Size; ++item) {
        drives[item] = state[layer.bias + output];
        rows[item] = call.input + within_group(first, item, length) * layer.inputs;
    }
    // A small group loads several fours of inputs before adding any, so the loads wait together.
    // A large group has loads enough in flight already.
    constexpr unsigned int ahead = Size >= 8u ? 1u : 4u / Size;
    const unsigned int whole = ahead > 1u ? layer.inputs / (4u * ahead) * (4u * ahead) : 0u;
    for (unsigned int feature = 0; feature < whole; feature += 4u * ahead) {
        float4 weight[ahead];
        float4 input[ahead][Size];
        for (unsigned int step = 0; step < ahead; ++step) {
            weight[step] = four_at(state, weights + feature + 4u * step);
            for (unsigned int item = 0; item < Size; ++item)
                input[step][item] = four_at(inputs, rows[item] + feature + 4u * step);
        }
        for (unsigned int step = 0; step < ahead; ++step)
            for (unsigned int item = 0; item < Size; ++item)
                drives[item] = add_four(drives[item], weight[step], input[step][item]);
    }
    for (unsigned int feature = whole; feature < layer.inputs / 4u * 4u; feature += 4u) {
        const float4 weight = four_at(state, weights + feature);
        for (unsigned int item = 0; item < Size; ++item)
            drives[item] = add_four(drives[item], weight, four_at(inputs, rows[item] + feature));
    }
    for (unsigned int feature = layer.inputs / 4u * 4u; feature < layer.inputs; ++feature) {
        const float weight = state[weights + feature];
        for (unsigned int item = 0; item < Size; ++item)
            drives[item] += weight * inputs[rows[item] + feature];
    }
    for (unsigned int item = 0; item < length; ++item) {
        const unsigned int element = (first + item) * layer.outputs + output;
        const float square = advance_neuron(state, chunk, call, element, drives[item]);
        if (call.supervised && layer.activation != SOFTMAX) chunk[call.squares + element] = square;
    }
}

// Turns one sample's potentials into rates that sum to one, then moves its errors.
static inline void settle_sample(device float *state, device float *chunk, Dispatch call,
                                 unsigned int sample) {
    const LayerLayout layer = call.layer;
    const unsigned int first = layer.rates + sample * layer.outputs;
    float highest = state[first];
    for (unsigned int output = 0; output < layer.outputs; ++output)
        highest = max(highest, state[first + output]);
    float total = 0;
    for (unsigned int output = 0; output < layer.outputs; ++output) {
        // Each power is of a distance below the highest potential, which cannot overflow.
        const float power = exp(state[first + output] - highest);
        state[first + output] = power;
        total += power;
    }
    const float factor = 1.0f / total;
    for (unsigned int output = 0; output < layer.outputs; ++output) {
        const unsigned int index = sample * layer.outputs + output;
        const float rate = state[first + output] * factor;
        state[first + output] = rate;
        // `advance_neuron` kept the rate of the step before here.
        if (learns_aligned(call))
            state[layer.alignment.rate_change + index] = rate - state[layer.alignment.rate_change + index];
        const float square = advance_signal(state, chunk, call, index, rate, rate);
        if (call.supervised) chunk[call.squares + index] = square;
    }
}

// Stores the error one (sample, input) pair carries back, and what learning the backward
// weights needs of it.
static inline void settle_feedback(device float *state, Dispatch call, unsigned int index, float total) {
    const LayerLayout layer = call.layer;
    const unsigned int sample = index / layer.inputs;
    const unsigned int feature = index % layer.inputs;
    const unsigned int row = sample * layer.outputs;
    state[layer.feedback + index] = total;
    if (learns_aligned(call))
        state[layer.alignment.input_noise + index] =
            noise_value(call.alignment.input_key, index, call.alignment.scale);
    if (!learns_backward(call)) return;
    // The error the forward weights imply less the error the backward weights carry. With
    // Phaseless Alignment Learning the aligned weights say what the forward weights imply.
    float implied = 0;
    if (reads_aligned(call)) {
        for (unsigned int output = 0; output < layer.outputs; ++output)
            implied += state[layer.alignment.aligned + feature * layer.outputs + output]
                       * state[layer.corrected_r + row + output];
    } else {
        for (unsigned int output = 0; output < layer.outputs; ++output)
            implied += state[layer.weights + output * layer.inputs + feature]
                       * state[layer.corrected_r + row + output];
    }
    float carried = 0;
    for (unsigned int output = 0; output < layer.outputs; ++output)
        carried += state[layer.backward + feature * layer.outputs + output]
                   * state[layer.corrected_m + row + output];
    state[layer.pull + index] = implied - carried;
}

// Element `index` is one input of the layer for one group of samples. Each total adds its
// products in output order, as it would alone, four errors to a load.
template <unsigned int Size>
static inline void feedback_samples(device float *state, Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int feature = index % layer.inputs;
    const unsigned int first = index / layer.inputs * Size;
    const unsigned int length = group_length(first, Size, call.batch);
    // The weight from output `output` to this input lies at `start + output * stride`.
    const bool backward = layer.backward != ABSENT;
    const unsigned int start = backward ? layer.backward + feature * layer.outputs : layer.weights + feature;
    const unsigned int stride = backward ? 1u : layer.inputs;
    float totals[Size];
    unsigned int rows[Size];
    for (unsigned int item = 0; item < Size; ++item) {
        totals[item] = 0;
        rows[item] = layer.errors + within_group(first, item, length) * layer.outputs;
    }
    const unsigned int whole = layer.outputs / 4u * 4u;
    for (unsigned int output = 0; output < whole; output += 4u) {
        const unsigned int at = start + output * stride;
        const float4 weight = backward ? four_at(state, at)
            : float4(state[at], state[at + stride], state[at + 2u * stride], state[at + 3u * stride]);
        for (unsigned int item = 0; item < Size; ++item)
            totals[item] = add_four(totals[item], weight, four_at(state, rows[item] + output));
    }
    for (unsigned int output = whole; output < layer.outputs; ++output) {
        const float weight = state[start + output * stride];
        for (unsigned int item = 0; item < Size; ++item)
            totals[item] += weight * state[rows[item] + output];
    }
    for (unsigned int item = 0; item < length; ++item)
        settle_feedback(state, call, (first + item) * layer.inputs + feature, totals[item]);
}


// The gradient parameter `position` steps along: its own where the layer keeps no velocities, else
// its velocity multiplied by the momentum with the gradient added, which is stored back. Nesterov's
// rule looks ahead: the parameter steps along that velocity times the momentum plus the gradient.
static inline float carried(device float *state, LayerLayout layer, unsigned int position, float gradient) {
    if (layer.descent.velocity == ABSENT) return gradient;
    const unsigned int velocity = layer.descent.velocity + position;
    state[velocity] = fma(layer.descent.momentum, state[velocity], gradient);
    return layer.descent.nesterov ? fma(layer.descent.momentum, state[velocity], gradient) : state[velocity];
}

// Adam's step for parameter `position`, before the learning rate, from its batch's mean gradient:
// both moments take the gradient, and the corrected first moment is divided by the root of the
// corrected second.
static inline float adam_direction(device float *state, Dispatch call, unsigned int position, float gradient) {
    const unsigned int first = call.layer.descent.velocity + position;
    const unsigned int second = call.layer.descent.second_moment + position;
    const float momentum = call.layer.descent.momentum;
    state[first] = momentum * state[first] + (1.0f - momentum) * gradient;
    state[second] = call.adam.second_decay * state[second] + (1.0f - call.adam.second_decay) * (gradient * gradient);
    return state[first] * call.adam.first_correction
           / (sqrt(state[second] * call.adam.second_correction) + call.adam.epsilon);
}

// Elements below the weight threads take one input for a group of outputs. The rest are biases.
// A layer's velocities and second moments hold its weights' first, then its biases'.
// Each gradient adds its samples in order, as it would alone.
template <unsigned int Size>
static inline void learn_outputs(device float *state, device float *chunk,
                                 Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int weight_threads = groups_of(layer.outputs, Size) * layer.inputs;
    if (index >= weight_threads) {
        const unsigned int output = index - weight_threads;
        const unsigned int position = layer.outputs * layer.inputs + output;
        const float sum = add_in_order(0, state, layer.errors + output, call.batch, layer.outputs);
        if (call.adam.stepping)
            state[layer.bias + output] += call.eta * adam_direction(state, call, position, sum / float(call.batch));
        else
            state[layer.bias + output] += call.eta * carried(state, layer, position, sum) / float(call.batch);
        return;
    }
    const device float *inputs = call.external_input ? chunk : state;
    const unsigned int feature = index % layer.inputs;
    const unsigned int first = index / layer.inputs * Size;
    const unsigned int length = group_length(first, Size, layer.outputs);
    float gradients[Size];
    unsigned int columns[Size];
    for (unsigned int item = 0; item < Size; ++item) {
        gradients[item] = 0;
        columns[item] = within_group(first, item, length);
    }
    if (Size >= 4u && length == Size) {
        // A whole group's errors lie side by side, so they load four at a time.
        // Several samples' values load before any of them is added, so the loads wait together:
        // sixteen errors in all, which a thread holds without crowding the others out.
        constexpr unsigned int ahead = Size >= 16u ? 1u : 16u / Size;
        const unsigned int whole = call.batch / ahead * ahead;
        for (unsigned int sample = 0; sample < whole; sample += ahead) {
            float input[ahead];
            float4 errors[ahead][(Size + 3u) / 4u];
            for (unsigned int step = 0; step < ahead; ++step) {
                input[step] = inputs[call.input + (sample + step) * layer.inputs + feature];
                for (unsigned int quarter = 0; quarter < Size / 4u; ++quarter)
                    errors[step][quarter] = four_at(state, layer.errors + (sample + step) * layer.outputs + first + 4u * quarter);
            }
            for (unsigned int step = 0; step < ahead; ++step)
                for (unsigned int quarter = 0; quarter < Size / 4u; ++quarter)
                    for (unsigned int lane = 0; lane < 4u; ++lane)
                        gradients[4u * quarter + lane] += errors[step][quarter][lane] * input[step];
        }
        for (unsigned int sample = whole; sample < call.batch; ++sample) {
            const float input = inputs[call.input + sample * layer.inputs + feature];
            const unsigned int row = layer.errors + sample * layer.outputs + first;
            for (unsigned int quarter = 0; quarter < Size / 4u; ++quarter) {
                const float4 errors = four_at(state, row + 4u * quarter);
                for (unsigned int lane = 0; lane < 4u; ++lane)
                    gradients[4u * quarter + lane] += errors[lane] * input;
            }
        }
    } else {
        // Several samples' values load before any of them is added, as in a whole group.
        constexpr unsigned int ahead = Size >= LOADS_AHEAD ? 1u : LOADS_AHEAD / Size;
        const unsigned int whole = call.batch / ahead * ahead;
        for (unsigned int sample = 0; sample < whole; sample += ahead) {
            float input[ahead];
            float errors[ahead][Size];
            for (unsigned int step = 0; step < ahead; ++step) {
                input[step] = inputs[call.input + (sample + step) * layer.inputs + feature];
                for (unsigned int item = 0; item < Size; ++item)
                    errors[step][item] = state[layer.errors + (sample + step) * layer.outputs + columns[item]];
            }
            for (unsigned int step = 0; step < ahead; ++step)
                for (unsigned int item = 0; item < Size; ++item)
                    gradients[item] += errors[step][item] * input[step];
        }
        for (unsigned int sample = whole; sample < call.batch; ++sample) {
            const float input = inputs[call.input + sample * layer.inputs + feature];
            const unsigned int row = layer.errors + sample * layer.outputs;
            for (unsigned int item = 0; item < Size; ++item)
                gradients[item] += state[row + columns[item]] * input;
        }
    }
    for (unsigned int item = 0; item < length; ++item) {
        const unsigned int position = (first + item) * layer.inputs + feature;
        const unsigned int weight = layer.weights + position;
        if (call.adam.stepping)
            state[weight] = state[weight] * call.weight_keep
                            + call.eta * adam_direction(state, call, position, gradients[item] / float(call.batch));
        else
            state[weight] = state[weight] * call.weight_keep
                            + call.eta * carried(state, layer, position, gradients[item]) / float(call.batch);
    }
}

// Element `index` is one backward weight, from one output to one input, and its aligned weight.
// The aligned weight moves toward the batch's correlation of its input's noise with its output's
// rate change, less its decay.
static inline void learn_backward_element(device float *state, Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int feature = index / layer.outputs;
    const unsigned int output = index % layer.outputs;
    if (learns_backward(call)) {
        float gradient = 0;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            gradient += state[layer.pull + sample * layer.inputs + feature]
                        * state[layer.corrected_m + sample * layer.outputs + output];
        state[layer.backward + index] += call.eta_backward * gradient / float(call.batch);
    }
    if (learns_aligned(call)) {
        float correlation = 0;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            correlation += state[layer.alignment.rate_change + sample * layer.outputs + output]
                           * state[layer.alignment.input_noise + sample * layer.inputs + feature];
        const float aligned = state[layer.alignment.aligned + index];
        state[layer.alignment.aligned + index] =
            aligned + call.alignment.rate * (correlation / float(call.batch) - call.alignment.decay * aligned);
    }
}

// A time constant after Adam moves its logarithm by the layer's rate along `descent`, the
// direction in which the loss falls, never below the step nor above LONGEST_TIME_IN_STEPS steps.
// Its first average lies at `first` and its second `outputs` on; `filled` says how far each has
// filled.
static inline float moved_time(device float *state, Dispatch call, unsigned int first, float time,
                               float descent, float2 filled) {
    const unsigned int second = first + call.layer.outputs;
    state[first] = TIME_FIRST_DECAY * state[first] + (1.0f - TIME_FIRST_DECAY) * descent;
    state[second] = TIME_SECOND_DECAY * state[second] + (1.0f - TIME_SECOND_DECAY) * (descent * descent);
    const float moved = time * exp(call.layer.time.rate * (state[first] / filled.x) / (sqrt(state[second] / filled.y) + TIME_EPSILON));
    if (moved < call.dt) return call.dt;
    return moved < call.dt * LONGEST_TIME_IN_STEPS ? moved : call.dt * LONGEST_TIME_IN_STEPS;
}

// Moves the time constants of one output neuron by Adam on their logarithms, along the credits of
// this step averaged over the batch and scaled by each time constant, as the CPU backend does.
static inline void learn_time_element(device float *state, Dispatch call, unsigned int output) {
    const unsigned int outputs = call.layer.outputs;
    const unsigned int moments = call.layer.time.moments;
    const unsigned int filled = moments + 4u * outputs + output;
    state[filled] = TIME_FIRST_DECAY * state[filled] + (1.0f - TIME_FIRST_DECAY);
    state[filled + outputs] = TIME_SECOND_DECAY * state[filled + outputs] + (1.0f - TIME_SECOND_DECAY);
    const float2 fill = float2(state[filled], state[filled + outputs]);
    const float batch = float(call.batch);
    const float tau_m = state[call.layer.time.tau_m + output];
    const float membrane = add_in_order(0, state, time_part(call, MEMBRANE_CREDIT) + output, call.batch, outputs) / batch;
    state[call.layer.time.tau_m + output] = moved_time(state, call, moments + output, tau_m, tau_m * membrane, fill);
    const float tau_r = state[call.layer.time.tau_r + output];
    const float prospective = add_in_order(0, state, time_part(call, PROSPECTIVE_CREDIT) + output, call.batch, outputs) / batch;
    state[call.layer.time.tau_r + output] = moved_time(state, call, moments + 2u * outputs + output, tau_r, tau_r * prospective, fill);
}
