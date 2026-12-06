"""
model.py
========
1-D CNN architecture for regressing the P-wave arrival time (auto-picking) on
acoustic traces sampled at 10 MHz.

--------------------------------------------------------------------------------
1. WHY A 1-D CNN (AND NOT AN MLP OR AN RNN)
--------------------------------------------------------------------------------
The first-arrival signature is a LOCAL and STATIONARY pattern: an abrupt
transition from a low-amplitude noise regime to a coherent wavelet. That pattern
is the same regardless of where it occurs in the trace. 1-D convolutions with
shared weights are exactly the right inductive bias for this — the network
learns ONE onset detector and slides it across the whole trace, instead of
learning an independent detector for each of the 2500 positions (which is what
an MLP would do, at an absurd parameter cost and without generalizing to picks
at rarely-seen positions).

RNN/LSTM were ruled out: 2500 time steps make sequential backprop slow, and
there is no real long-range dependency to model — the onset is decided by a
neighbourhood a few microseconds wide.

--------------------------------------------------------------------------------
2. THE MOST IMPORTANT DECISION: NO GLOBAL AVERAGE POOLING
--------------------------------------------------------------------------------
A CNN built for classification usually ends in GlobalAveragePooling, which is
deliberately TRANSLATION-INVARIANT: it tells whether a pattern is present, not
where it is. Picking asks the opposite question, the instant of the onset. It
is a LOCALIZATION task, which requires EQUIVARIANCE, not invariance. A GAP
layer would collapse the time axis and destroy the information to be regressed.

That is why the encoder preserves the time axis all the way through and the head
uses Flatten: each unit of the flattened vector is anchored to a specific time
position, and the dense layer learns to read that "timeline of activations". The
1x1 bottleneck before the Flatten keeps that vector (and the parameter count)
under control.

--------------------------------------------------------------------------------
3. HYPERPARAMETERS — RATIONALE
--------------------------------------------------------------------------------
* Decreasing kernels (9 -> 7 -> 5 -> 3)
  The arrivals have a median dominant frequency of 0.23 MHz (power spectrum of
  the 25.6 us that follow the manual pick, all 49,213 waveforms; see
  feature_correlation.py), a period of about 4.3 us, or 43 samples at 10 MHz.
  A 9-sample kernel (0.9 us) in the first layer spans about one fifth of that
  period, so the first layer responds to local changes of the signal, such as
  the onset itself, rather than to whole oscillations. Deeper layers operate on
  an already decimated signal, where each sample represents more physical time:
  each position of the last convolutional feature map depends on 384 input
  samples (38.4 us), about nine dominant periods, so small kernels there already
  cover the shape of the waveform after the onset, and enlarging them would only
  spend parameters. The kernel lengths were fixed by design, not optimized.

* Increasing filters (16 -> 32 -> 64 -> 128)
  Compensates the loss of temporal resolution with an increase in "vocabulary"
  resolution: few low-level primitives (edges, half-cycles) at the input, many
  abstract combinations (wavelet shapes, noise/signal contrasts) at the top. The
  rule of thumb of doubling channels at every decimation keeps the per-layer
  cost roughly constant.

* Two Conv layers per block before pooling
  Two stacked 9-kernels give a 17-sample receptive field with fewer parameters
  and one extra non-linearity compared with a single 17-kernel (the classic VGG
  argument). More discriminative capacity per parameter spent.

* MaxPooling (rather than strided convolution)
  The max is literally a local energy detector: "did the onset pattern appear
  anywhere in this window?". That mirrors what classical pickers (STA/LTA,
  Akaike/AIC) compute — energy ratios over sliding windows. Total decimation of
  64x: the final output has 39 positions, each spanning 6.4 us. This does NOT
  limit precision to 6.4 us: the sub-bin position is encoded in the activation
  pattern across the 64 channels, and the dense layer decodes it — the same
  mechanism by which object detectors regress boxes with sub-cell precision.

* ReLU
  Beyond its low cost and the absence of gradient saturation, half-wave
  rectification followed by max-pooling is a direct approximation of an ENVELOPE
  DETECTOR — exactly the operation a geophysicist would apply by hand to
  highlight the arrival of energy. The inductive bias matches the domain.

* BatchNormalization after the Conv and BEFORE the activation
  Acoustic traces have a wide dynamic range and variable SNR across
  acquisitions. Even with per-trace input normalization, internal activation
  statistics drift between layers. BN recenters/rescales each activation map,
  which (i) allows a larger learning rate without diverging, (ii) reduces
  sensitivity to initialization and (iii) already provides mild stochastic
  regularization through mini-batch statistic noise. Since BN learns the shift
  term (beta), `use_bias=False` on the convolutions avoids a redundant
  parameter.

* Dropout ONLY in the dense head (0.30 / 0.20), never in the convolutional blocks
  Spatial dropout in convolutional layers erases whole time positions, which in
  a LOCALIZATION task amounts to erasing the evidence of the onset — it usually
  degrades precision. In the conv blocks, regularization is handled by BN, by
  weight sharing and by the time-shift augmentation. The dense head is where
  most of the parameters live (and therefore where overfitting lives), so that
  is where dropout acts.

* Output: 1 neuron, LINEAR activation
  Continuous-valued regression with no hard bounds. Any saturation
  (sigmoid/tanh) would flatten the gradients precisely in the tail of the pick
  distribution (which spans -48.5 to +135.2 us) and bias the extreme
  predictions.
"""

from __future__ import annotations

import keras
from keras import layers

from data_loader import N_SAMPLES


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
def _conv_block(x, filters: int, kernel_size: int, pool: int, name: str):
    """Conv -> BN -> ReLU  (x2)  ->  MaxPool.

    `padding='same'` keeps the length predictable along the stack, so that the
    total decimation is exactly the product of the pools — important for
    computing the receptive field and the head size.
    """
    for i in (1, 2):
        x = layers.Conv1D(
            filters,
            kernel_size,
            padding="same",
            use_bias=False,          # redundant with BatchNorm's beta
            kernel_initializer="he_normal",   # paired with ReLU
            name=f"{name}_conv{i}",
        )(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return layers.MaxPooling1D(pool, name=f"{name}_pool")(x)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model(
    input_length: int = N_SAMPLES,
    width: float = 1.0,
    dropout_conv_head: float = 0.30,
    dropout_dense: float = 0.20,
    dense_units: int = 128,
    bottleneck_filters: int = 64,
    name: str = "PPicker1D",
) -> keras.Model:
    """Build the 1-D auto-picking CNN.

    Parameters
    ----------
    input_length : int
        Number of samples per trace (2500 in the current dataset).
    width : float
        Global multiplier for the number of filters. Useful for ablation studies
        (0.5 = leaner model, 2.0 = more capacity) without rewriting the
        architecture.
    dropout_conv_head, dropout_dense : float
        Dropout rates in the head. The first is larger because it acts on the
        flattened vector, of far higher dimensionality.
    bottleneck_filters : int
        1x1 convolution applied before the Flatten. Reduces the channel
        dimension (128 -> 64) and with it the size of the flattened vector and
        the cost of the dense layer — by half — without touching temporal
        resolution.

    Returns
    -------
    keras.Model
        Uncompiled model. Input (batch, input_length, 1); output (batch, 1) with
        the arrival time in microseconds.
    """
    w = lambda f: max(8, int(round(f * width)))  # noqa: E731

    inp = layers.Input(shape=(input_length, 1), name="waveform")

    # Encoder — total decimation 4*4*2*2 = 64x
    x = _conv_block(inp, w(16), 9, 4, "block1")   # 2500 -> 625
    x = _conv_block(x,   w(32), 7, 4, "block2")   #  625 -> 156
    x = _conv_block(x,   w(64), 5, 2, "block3")   #  156 ->  78
    x = _conv_block(x,   w(128), 3, 2, "block4")  #   78 ->  39

    # Channel bottleneck (1x1): compresses depth, preserves time
    x = layers.Conv1D(
        w(bottleneck_filters), 1, padding="same", use_bias=False,
        kernel_initializer="he_normal", name="bottleneck_conv",
    )(x)
    x = layers.BatchNormalization(name="bottleneck_bn")(x)
    x = layers.Activation("relu", name="bottleneck_relu")(x)

    # LOCALIZATION head — Flatten preserves the temporal anchor (see docstring)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(dropout_conv_head, name="drop1")(x)
    x = layers.Dense(dense_units, activation="relu",
                     kernel_initializer="he_normal", name="dense1")(x)
    x = layers.Dropout(dropout_dense, name="drop2")(x)
    out = layers.Dense(1, activation="linear", name="p_arrival_us")(x)

    return keras.Model(inp, out, name=name)


# --------------------------------------------------------------------------- #
# Loss function
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable(package="tcc")
class HuberUs(keras.losses.Loss):
    """Huber loss with `delta` expressed in microseconds.

    WHY NOT USE `keras.losses.Huber` DIRECTLY
    -----------------------------------------
    In Keras 3.10, `keras.losses.Huber.get_config()` returns only
    `{'name', 'reduction'}` — the `delta` parameter is NOT serialized (it is
    captured inside the function wrapper). Practical consequence: when reloading
    a checkpoint with `keras.models.load_model()`, delta silently reverts to the
    default 1.0 instead of the 2.0 used during training. The model keeps working
    and no warning is emitted — only the reported `loss` value changes, which is
    easy to miss and would make the thesis metric inconsistent between the
    training session and the evaluation session.

    This implementation declares `delta` in `get_config()`, so the save/load
    round-trip preserves the loss definition. Numerically identical to the
    canonical Huber:

        L(e) = 0.5 * e^2                    , if |e| <= delta
        L(e) = delta * (|e| - 0.5 * delta)  , otherwise
    """

    def __init__(self, delta: float = 2.0, name: str = "huber_us", **kwargs):
        super().__init__(name=name, **kwargs)
        self.delta = float(delta)

    def call(self, y_true, y_pred):
        err = y_pred - y_true
        abs_err = keras.ops.abs(err)
        d = self.delta
        return keras.ops.where(
            abs_err <= d,
            0.5 * keras.ops.square(err),
            d * (abs_err - 0.5 * d),
        )

    def get_config(self):
        return {**super().get_config(), "delta": self.delta}


# --------------------------------------------------------------------------- #
# Domain metrics
# --------------------------------------------------------------------------- #
@keras.saving.register_keras_serializable(package="tcc")
class PickAccuracy(keras.metrics.Metric):
    """Fraction of picks with absolute error below `tolerance_us`.

    MAE alone hides the behaviour of the tail: a MAE of 1.0 us may come from
    "every trace is off by 1 us" or from "95% land within 0.2 us and 5% are off
    by 15 us". Those are completely different diagnoses. This metric answers the
    question that matters in practice: on what fraction of traces is the
    automatic pick usable without manual review?
    """

    def __init__(self, tolerance_us: float = 1.0, name: str | None = None, **kwargs):
        super().__init__(name=name or f"acc_{tolerance_us:g}us".replace(".", "p"),
                         **kwargs)
        self.tolerance_us = float(tolerance_us)
        self.hits = self.add_weight(name="hits", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        err = keras.ops.abs(keras.ops.squeeze(y_pred, -1)
                            - keras.ops.squeeze(y_true, -1))
        ok = keras.ops.cast(err <= self.tolerance_us, "float32")
        self.hits.assign_add(keras.ops.sum(ok))
        self.total.assign_add(keras.ops.cast(keras.ops.size(ok), "float32"))

    def result(self):
        return self.hits / keras.ops.maximum(self.total, 1.0)

    def reset_state(self):
        self.hits.assign(0.0)
        self.total.assign(0.0)

    def get_config(self):
        return {**super().get_config(), "tolerance_us": self.tolerance_us}


def default_metrics() -> list:
    """MAE and RMSE in microseconds + hit rates at 0.5 / 1 / 2 us."""
    return [
        keras.metrics.MeanAbsoluteError(name="mae_us"),
        keras.metrics.RootMeanSquaredError(name="rmse_us"),
        PickAccuracy(0.5),
        PickAccuracy(1.0),
        PickAccuracy(2.0),
    ]


def compile_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
    huber_delta: float = 2.0,
    clipnorm: float = 1.0,
) -> keras.Model:
    """Compile with Huber + Adam.

    LOSS — Huber(delta=2.0 us)
        The labels come from MANUAL picking over ~49k traces; gross annotation
        errors are inevitable, and the distribution is heavy-tailed (98% of the
        picks lie in [-14, +14] us, but values reach +135 us). Under MSE the
        gradient grows linearly with the error, so a handful of outliers
        dominates the weight updates and pulls the model away from the precision
        regime. Huber is quadratic for |error| < delta — keeping the fine
        sub-microsecond sensitivity, which is where the task is actually decided
        — and linear above that, bounding the influence of each outlier. With
        the target in microseconds, delta = 2.0 has a direct physical reading:
        "above 2 us I treat the example as suspect of a labelling error".
        (Plain MAE would be too robust: a constant-magnitude gradient near zero
        hinders fine convergence.)

    OPTIMIZER — Adam, lr=1e-3
        Adam's per-parameter learning rates cope well with the strong gradient
        scale imbalance between the shallow convolutional blocks and the dense
        head. 1e-3 is the safe default with BatchNorm; decay is left to
        ReduceLROnPlateau (see the notebook), preferable to a fixed schedule
        because it does not require knowing the training duration in advance.

    clipnorm=1.0
        Cheap safeguard: a batch containing an extreme outlier can produce a
        huge gradient and destabilize the BN statistics.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate,
                                        clipnorm=clipnorm),
        loss=HuberUs(delta=huber_delta),   # see the HuberUs docstring
        metrics=default_metrics(),
    )
    return model


if __name__ == "__main__":
    m = compile_model(build_model())
    m.summary()
    print(f"\nTotal parameters: {m.count_params():,}")
