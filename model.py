
# model.py
import tensorflow as tf
from keras import layers

class TransformerBlock(layers.Layer):
    def __init__(self, embedding_dim, num_heads, ffn_dim, dropout_rate):
        super().__init__()
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embedding_dim // num_heads, dropout=dropout_rate)
        self.ffn = tf.keras.Sequential([layers.Dense(ffn_dim, activation="gelu"), layers.Dense(embedding_dim)])
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, x, training=False):
        # Causal self-attention (masking future tokens)
        attn_output = self.attention(query=x, value=x, key=x, use_causal_mask=True, training=training) #no attending to future tokens
        x = self.norm1(x + self.dropout1(attn_output, training=training))

        ffn_output = self.ffn(x, training=training)
        x = self.norm2(x + self.dropout2(ffn_output, training=training))
        return x

class GPTModel(tf.keras.Model):
    def __init__(self, vocab_size, context_length, embedding_dim, num_heads, num_layers, ffn_dim, dropout_rate):
        super().__init__()
        self.token_embedding = layers.Embedding(vocab_size, embedding_dim)
        self.position_embedding = layers.Embedding(context_length, embedding_dim)
        self.dropout = layers.Dropout(dropout_rate)
        self.transformer_blocks = [TransformerBlock(embedding_dim, num_heads, ffn_dim, dropout_rate) for _ in range(num_layers)]
        self.final_norm = layers.LayerNormalization(epsilon=1e-5)
        self.output_layer = layers.Dense(vocab_size)

    def call(self, inputs, training=False):
        # inputs: shape (batch_size, seq_length)
        seq_len = tf.shape(inputs)[1]
        # Create position indices [0, 1, ..., seq_len-1]
        positions = tf.range(seq_len)
        # Embed tokens and positions
        x = self.token_embedding(inputs) + self.position_embedding(positions)
        x = self.dropout(x, training=training)
        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x = block(x, training=training)
        x = self.final_norm(x)
        logits = self.output_layer(x)  # (batch_size, seq_length, vocab_size)
        
        return logits
