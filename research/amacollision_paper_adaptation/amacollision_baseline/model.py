"""TF1/RLlib 0.8.4 continuous Actor-Critic with two explicit LSTM layers."""

import numpy as np
from ray.rllib.models.tf.tf_modelv2 import TFModelV2
from ray.rllib.policy.rnn_sequencing import add_time_dimension
from ray.rllib.utils import try_import_tf
from .protocol import MODEL_SPEC

tf = try_import_tf()


class AMAPaperModel(TFModelV2):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        super(AMAPaperModel, self).__init__(obs_space, action_space, num_outputs, model_config, name)
        if tuple(action_space.shape) != (2,) or num_outputs != 4:
            raise ValueError("AMACollision requires a 2-D continuous Gaussian action space")
        image = tf.keras.layers.Input(shape=(88, 200, 3), name="semantic_image")
        measurements = tf.keras.layers.Input(shape=(10,), name="measurements")
        vision = image
        for index, (channels, kernel, stride) in enumerate(zip(MODEL_SPEC["conv_channels"], MODEL_SPEC["conv_kernels"], MODEL_SPEC["conv_strides"])):
            vision = tf.keras.layers.Conv2D(channels, kernel, strides=stride, padding="valid", activation="relu", name="conv%d" % (index + 1))(vision)
        vision = tf.keras.layers.Flatten()(vision)
        vision = tf.keras.layers.Dense(512, activation="relu", name="image_features")(vision)
        measured = measurements
        for index, units in enumerate(MODEL_SPEC["measurement_fc"]):
            measured = tf.keras.layers.Dense(units, activation="relu", name="measurement_fc%d" % index)(measured)
        self.encoder = tf.keras.Model([image, measurements], tf.keras.layers.Concatenate()([vision, measured]))

        sequence = tf.keras.layers.Input(shape=(None, 576), name="feature_sequence")
        lengths = tf.keras.layers.Input(shape=(), dtype=tf.int32, name="sequence_lengths")
        states = [tf.keras.layers.Input(shape=(64,), name="state_%d" % i) for i in range(4)]
        mask = tf.keras.layers.Lambda(lambda x: tf.sequence_mask(x[0], maxlen=tf.shape(x[1])[1]), name="sequence_mask")([lengths, sequence])
        hidden, h1, c1 = tf.keras.layers.LSTM(64, return_sequences=True, return_state=True, name="lstm1")(
            sequence, mask=mask, initial_state=states[:2])
        hidden, h2, c2 = tf.keras.layers.LSTM(64, return_sequences=True, return_state=True, name="lstm2")(
            hidden, mask=mask, initial_state=states[2:])
        for index, units in enumerate(MODEL_SPEC["fc"]):
            hidden = tf.keras.layers.Dense(units, activation="relu", name="shared_fc%d" % index)(hidden)
        actor = tf.keras.layers.Dense(64, activation="relu", name="actor_hidden")(hidden)
        means = tf.keras.layers.Dense(2, activation="tanh", name="action_means")(actor)
        # State-independent log std is a distribution parameter, not a third action.
        log_std = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer=tf.keras.initializers.Constant(-1.0), name="action_log_std")(
            tf.keras.layers.Lambda(lambda x: tf.zeros_like(x[..., :1]))(hidden))
        logits = tf.keras.layers.Concatenate()([means, log_std])
        value = tf.keras.layers.Dense(64, activation="relu", name="value_hidden")(hidden)
        value = tf.keras.layers.Dense(1, name="value")(value)
        self.recurrent = tf.keras.Model([sequence, lengths] + states, [logits, value, h1, c1, h2, c2])
        self.register_variables(self.encoder.variables + self.recurrent.variables)
        self._value_out = None

    def get_initial_state(self):
        return [np.zeros(64, dtype=np.float32) for _ in range(4)]

    def forward(self, input_dict, state, seq_lens):
        image, measurements = input_dict["obs"]
        features = self.encoder([tf.cast(image, tf.float32), tf.cast(measurements, tf.float32)])
        sequence = add_time_dimension(features, seq_lens)
        logits, self._value_out, h1, c1, h2, c2 = self.recurrent([sequence, seq_lens] + state)
        return tf.reshape(logits, [-1, self.num_outputs]), [h1, c1, h2, c2]

    def value_function(self):
        return tf.reshape(self._value_out, [-1])
