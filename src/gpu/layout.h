// The host and device use the same 32-bit scalar layout.

// The offset of a part a layer does not have.
#define ABSENT 0xFFFFFFFFu

// The activations, numbered as the CPU backend numbers them.
#define HYPERBOLIC_TANGENT 1u
#define LOGISTIC 2u
#define RECTIFIER 3u
#define SOFTMAX 4u
#define LEAKY_RECTIFIER 5u
#define EXPONENTIAL_LINEAR 6u
#define SOFTPLUS 7u

// The slope of the leaky rectifier below zero.
#define LEAK 0.01f

// Where a layer with backward weights keeps what Phaseless Alignment Learning needs: the aligned
// weights, each neuron's rate change over the step, and the noise each input's neuron received.
struct AlignmentLayout {
    unsigned int aligned, rate_change, input_noise;
};

// How a chunk runs Adam, where `stepping` is set: how many Adam steps the network took before the
// chunk, how the second moments decay, and what keeps a step finite where a second moment is zero.
struct AdamLayout {
    unsigned int stepping, first_step;
    float second_decay, epsilon;
};

// Where a layer keeps each forward weight's velocity and then each bias's, and Adam's second
// moments in the same order, or ABSENT where it keeps none; what multiplies each velocity before a
// step's gradient is added to it, or decays it under Adam; whether a step looks ahead by Nesterov's
// rule; how the chunk runs Adam; and what the layer multiplies the chunk's learning rate and weight
// decay by.
struct DescentLayout {
    unsigned int velocity, second_moment;
    float momentum;
    unsigned int nesterov;
    AdamLayout adam;
    float eta_scale;
};

// Where a layer keeps its own time constants, one per neuron, or ABSENT to use the call's; where
// it keeps what learning them needs, five runs of batch times outputs values from `traces` and six
// of outputs values from `moments`, or ABSENT where they stay as they are; and how far a step moves
// each time constant's logarithm.
struct TimeLayout {
    unsigned int tau_m, tau_r, traces, moments;
    float rate;
};

struct LayerLayout {
    unsigned int inputs, outputs;
    unsigned int weights, bias, soma, error_state, rates, errors, feedback;
    unsigned int activation;
    TimeLayout time;
    // Weights that carry errors to the inputs, inputs as rows, or ABSENT to use the transposed weights.
    unsigned int backward;
    // What learning the backward weights keeps: each error's last slope, the errors with their
    // second difference scaled out by each time constant, and the pull on each input.
    unsigned int error_slope, corrected_m, corrected_r, pull;
    AlignmentLayout alignment;
    DescentLayout descent;
};

// What one layer's step needs of Phaseless Alignment Learning. `scale` is the noise one count of
// a drawn integer is worth, or zero where it is off. The layer's neurons receive noise from stream
// `key` when `noisy` is set; `input_key` is the stream of the layer below.
struct AlignmentCall {
    float scale, rate, decay;
    unsigned int noisy, key, input_key;
};

// What one layer's step needs of Adam: whether it steps by Adam, the decay of the second moments,
// epsilon, and the bias corrections of the first and second moments at this step.
struct AdamCall {
    unsigned int stepping;
    float second_decay, epsilon, first_correction, second_correction;
};

struct Dispatch {
    LayerLayout layer;
    unsigned int batch, input, signal, squares, capture;
    unsigned int external_input, external_signal, supervised, recording;
    // weight_keep scales the weights before each update: one less eta times the weight decay.
    float dt, tau_m, tau_r, eta, eta_backward, weight_keep;
    AlignmentCall alignment;
    AdamCall adam;
};

// How far apart the networks of a population lie. Network `n` keeps each part
// `n` strides after the first network's. `input` and `signal` are strides in
// whichever buffer the layer reads them from.
struct NetworkStrides {
    unsigned int count, state, input, signal, squares, capture;
};

// One layer's work for one step of every network. `call` describes the first network.
struct PopulationDispatch {
    Dispatch call;
    NetworkStrides strides;
};

// One sum per network over `count` values, written to that network's `loss`.
struct LossReduction {
    unsigned int squares, loss, count, steps;
    unsigned int square_stride, loss_stride;
};

// What a segment's threads do.
#define FORWARD_WORK 0u
#define FEEDBACK_WORK 1u
#define LEARN_WORK 2u
#define SETTLE_WORK 3u
#define LEARN_BACKWARD_WORK 4u
#define LEARN_TIME_WORK 5u
#define REDUCE_WORK 6u
// One layer of a sweep, with its feedback or without.
#define SWEEP_WORK 7u
#define SWEEP_SILENT_WORK 8u

// A sweep's threadgroups each advance as many samples through every layer of a step as give
// each of the widest layer's neurons a thread of SWEEP_THREADS, and at least one sample. A
// threadgroup has SWEEP_THREADS threads where the device allows that many.
#define SWEEP_THREADS 64u

// A thread of a forward or feedback segment takes a group of samples, and one of a learning
// segment a group of outputs, so every weight or input it loads serves each item of its group.
// A segment takes the largest groups, of sixteen, eight or four items, that leave it at least
// THREADS_TO_KEEP threads in all its networks, so it keeps threads enough to hide the latency
// of its loads. A smaller segment takes one item per thread.
#define LARGEST_GROUP 16u
#define THREADS_TO_KEEP 1024u

// One piece of work for `threads` threads, or for `threads` threadgroups in a sweep. A reducing
// segment reads `reduction` and the others read `every`. `timed_slot` is the host's.
struct Segment {
    unsigned int kind, threads, timed_slot;
    PopulationDispatch every;
    LossReduction reduction;
};

// A run of segments that one dispatch covers.
struct Slot {
    unsigned int first, count;
};
