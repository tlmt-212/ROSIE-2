#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SR-GNN Model Implementation using TensorFlow 2.x
For Action Sequence Prediction
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class GatedGraphConvolution(layers.Layer):
    """Gated Graph Neural Network layer"""
    
    def __init__(self, hidden_size, dropout_rate=0.0, **kwargs):
        super(GatedGraphConvolution, self).__init__(**kwargs)
        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate
        
    def build(self, input_shape):
        # Weight matrices for input and output edges
        self.W_in = self.add_weight(
            name='W_in',
            shape=(self.hidden_size, self.hidden_size),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b_in = self.add_weight(
            name='b_in',
            shape=(self.hidden_size,),
            initializer='zeros',
            trainable=True
        )
        
        self.W_out = self.add_weight(
            name='W_out',
            shape=(self.hidden_size, self.hidden_size),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b_out = self.add_weight(
            name='b_out',
            shape=(self.hidden_size,),
            initializer='zeros',
            trainable=True
        )
        
        # GRU cell for update
        self.gru_cell = layers.GRUCell(self.hidden_size)
        self.dropout = layers.Dropout(self.dropout_rate)
        
        super(GatedGraphConvolution, self).build(input_shape)
    
    def call(self, inputs, training=False):
        """
        Args:
            inputs: tuple of (node_embeddings, adj_in, adj_out)
                node_embeddings: [batch_size, max_nodes, hidden_size]
                adj_in: [batch_size, max_nodes, max_nodes]
                adj_out: [batch_size, max_nodes, max_nodes]
        """
        node_embeddings, adj_in, adj_out = inputs
        batch_size = tf.shape(node_embeddings)[0]
        max_nodes = tf.shape(node_embeddings)[1]
        
        # Transform node embeddings
        # [batch_size * max_nodes, hidden_size]
        h_flat = tf.reshape(node_embeddings, [-1, self.hidden_size])
        
        # Apply transformations
        h_in = tf.matmul(h_flat, self.W_in) + self.b_in
        h_in = tf.reshape(h_in, [batch_size, max_nodes, self.hidden_size])
        
        h_out = tf.matmul(h_flat, self.W_out) + self.b_out
        h_out = tf.reshape(h_out, [batch_size, max_nodes, self.hidden_size])
        
        # Aggregate messages from neighbors
        # [batch_size, max_nodes, hidden_size]
        msg_in = tf.matmul(adj_in, h_in)
        msg_out = tf.matmul(adj_out, h_out)
        
        # Concatenate messages
        messages = tf.concat([msg_in, msg_out], axis=-1)
        
        # Update node embeddings with GRU
        # Reshape for GRU: [batch_size * max_nodes, 2 * hidden_size]
        messages_flat = tf.reshape(messages, [-1, 2 * self.hidden_size])
        h_flat = tf.reshape(node_embeddings, [-1, self.hidden_size])
        
        # GRU update
        _, h_new = self.gru_cell(messages_flat, [h_flat])
        
        # Reshape back
        h_new = tf.reshape(h_new, [batch_size, max_nodes, self.hidden_size])
        
        # Apply dropout
        h_new = self.dropout(h_new, training=training)
        
        return h_new


class SessionGraphAttention(layers.Layer):
    """Session-based attention mechanism"""
    
    def __init__(self, hidden_size, **kwargs):
        super(SessionGraphAttention, self).__init__(**kwargs)
        self.hidden_size = hidden_size
        
    def build(self, input_shape):
        self.W_1 = self.add_weight(
            name='W_1',
            shape=(self.hidden_size, self.hidden_size),
            initializer='glorot_uniform',
            trainable=True
        )
        
        self.W_2 = self.add_weight(
            name='W_2',
            shape=(self.hidden_size, self.hidden_size),
            initializer='glorot_uniform',
            trainable=True
        )
        
        self.v = self.add_weight(
            name='v',
            shape=(self.hidden_size, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        
        self.b = self.add_weight(
            name='b',
            shape=(self.hidden_size,),
            initializer='zeros',
            trainable=True
        )
        
        super(SessionGraphAttention, self).build(input_shape)
    
    def call(self, inputs):
        """
        Args:
            inputs: tuple of (session_embeddings, last_embedding, mask)
                session_embeddings: [batch_size, max_len, hidden_size]
                last_embedding: [batch_size, hidden_size]
                mask: [batch_size, max_len]
        """
        session_embeddings, last_embedding, mask = inputs
        batch_size = tf.shape(session_embeddings)[0]
        max_len = tf.shape(session_embeddings)[1]
        
        # Compute attention scores
        # [batch_size, 1, hidden_size]
        last_h = tf.expand_dims(last_embedding, 1)
        last_h = tf.matmul(
            tf.reshape(last_h, [-1, self.hidden_size]),
            self.W_1
        )
        last_h = tf.reshape(last_h, [batch_size, 1, self.hidden_size])
        
        # [batch_size, max_len, hidden_size]
        seq_h = tf.matmul(
            tf.reshape(session_embeddings, [-1, self.hidden_size]),
            self.W_2
        )
        seq_h = tf.reshape(seq_h, [batch_size, max_len, self.hidden_size])
        
        # [batch_size, max_len, hidden_size]
        m = tf.nn.sigmoid(last_h + seq_h + self.b)
        
        # [batch_size, max_len, 1]
        scores = tf.matmul(
            tf.reshape(m, [-1, self.hidden_size]),
            self.v
        )
        scores = tf.reshape(scores, [batch_size, max_len, 1])
        
        # Apply mask
        mask_expanded = tf.expand_dims(mask, -1)
        scores = scores * mask_expanded + (1 - mask_expanded) * (-1e9)
        
        # Softmax to get attention weights
        alpha = tf.nn.softmax(scores, axis=1)
        
        # Weighted sum
        # [batch_size, hidden_size]
        context = tf.reduce_sum(session_embeddings * alpha, axis=1)
        
        return context, alpha


class SRGNN(keras.Model):
    """Session-based Recommendation with Graph Neural Networks"""
    
    def __init__(self,
                 n_actions,
                 n_locations=None,
                 n_contexts=None,
                 hidden_size=128,
                 embedding_dim=128,
                 n_layers=1,
                 dropout_rate=0.2,
                 use_location=False,
                 use_context=False,
                 **kwargs):
        super(SRGNN, self).__init__(**kwargs)
        
        self.n_actions = n_actions
        self.n_locations = n_locations
        self.n_contexts = n_contexts
        self.hidden_size = hidden_size
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.use_location = use_location
        self.use_context = use_context
        
        # Action embedding
        self.action_embedding = layers.Embedding(
            input_dim=n_actions + 1,  # +1 for padding
            output_dim=embedding_dim,
            mask_zero=True,
            name='action_embedding'
        )
        
        # Optional: location embedding
        if use_location and n_locations:
            self.location_embedding = layers.Embedding(
                input_dim=n_locations + 1,
                output_dim=embedding_dim,
                mask_zero=True,
                name='location_embedding'
            )
            # Projection layer to combine action + location embeddings
            self.embedding_projection = layers.Dense(
                hidden_size,
                activation='tanh',
                name='embedding_projection'
            )
        else:
            # Simple projection if no location
            if embedding_dim != hidden_size:
                self.embedding_projection = layers.Dense(
                    hidden_size,
                    activation='tanh',
                    name='embedding_projection'
                )
            else:
                self.embedding_projection = None
        
        # Optional: context embedding (for sequence-level context)
        if use_context and n_contexts:
            self.context_embedding = layers.Embedding(
                input_dim=n_contexts + 1,
                output_dim=hidden_size,
                mask_zero=False,
                name='context_embedding'
            )
        
        # Graph convolution layers
        self.gnn_layers = [
            GatedGraphConvolution(hidden_size, dropout_rate)
            for _ in range(n_layers)
        ]
        
        # Attention mechanism
        self.attention = SessionGraphAttention(hidden_size)
        
        # Output layer for hybrid approach
        self.W_hybrid = layers.Dense(
            hidden_size,
            activation=None,
            name='hybrid_transform'
        )
        
        # Dropout layers
        self.dropout = layers.Dropout(dropout_rate)
        
        # Output item embedding layer (for prediction)
        # This projects item embeddings to hidden_size for computing logits
        if embedding_dim != hidden_size or use_location:
            self.item_output_projection = layers.Dense(
                hidden_size,
                use_bias=False,
                name='item_output_projection'
            )
        else:
            self.item_output_projection = None
        
    def call(self, inputs, training=False):
        """
        Forward pass
        Args:
            inputs: dict containing:
                - items: [batch_size, max_len]
                - mask: [batch_size, max_len]
                - adj_in: [batch_size, max_nodes, max_nodes]
                - adj_out: [batch_size, max_nodes, max_nodes]
                - alias_inputs: [batch_size, max_len]
                - locations: [batch_size, max_len] (optional)
                - contexts: [batch_size] (optional)
        Returns:
            logits: [batch_size, n_actions]
        """
        items = inputs['items']
        mask = inputs['mask']
        adj_in = inputs['adj_in']
        adj_out = inputs['adj_out']
        alias_inputs = inputs['alias_inputs']
        
        batch_size = tf.shape(items)[0]
        
        # Get action embeddings
        # [batch_size, max_nodes, embedding_dim]
        h = self.action_embedding(items)
        
        # Add location embeddings if available
        if self.use_location and 'locations' in inputs:
            loc_emb = self.location_embedding(inputs['locations'])
            # Concatenate and project to hidden size
            h_combined = tf.concat([h, loc_emb], axis=-1)
            h = self.embedding_projection(h_combined)
        elif self.embedding_projection is not None:
            # Project to hidden size if dimensions don't match
            h = self.embedding_projection(h)
        
        # Apply GNN layers
        for gnn_layer in self.gnn_layers:
            h = gnn_layer([h, adj_in, adj_out], training=training)
        
        # Get sequence representation using alias
        # Map from nodes back to sequence positions
        batch_indices = tf.reshape(
            tf.tile(tf.expand_dims(tf.range(batch_size), 1), [1, tf.shape(alias_inputs)[1]]),
            [-1]
        )
        alias_flat = tf.reshape(alias_inputs, [-1])
        indices = tf.stack([batch_indices, alias_flat], axis=1)
        
        # [batch_size, max_len, hidden_size]
        seq_h = tf.gather_nd(h, indices)
        seq_h = tf.reshape(seq_h, [batch_size, -1, self.hidden_size])
        
        # Get last item embedding
        seq_len = tf.reduce_sum(mask, axis=1, keepdims=True)
        last_indices = tf.cast(seq_len - 1, tf.int32)
        batch_range = tf.expand_dims(tf.range(batch_size), 1)
        last_idx = tf.concat([batch_range, last_indices], axis=1)
        last_h = tf.gather_nd(seq_h, last_idx)
        
        # Apply attention
        context_h, _ = self.attention([seq_h, last_h, mask])
        
        # Hybrid: combine context and last
        combined = tf.concat([context_h, last_h], axis=-1)
        combined = self.W_hybrid(combined)
        combined = self.dropout(combined, training=training)
        
        # Add context embedding if available (sequence-level context)
        if self.use_context and 'contexts' in inputs:
            ctx_emb = self.context_embedding(inputs['contexts'])
            # Element-wise addition (both should be [batch_size, hidden_size])
            combined = combined + ctx_emb
        
        # Get output embeddings (all action embeddings)
        all_items = tf.range(1, self.n_actions + 1)
        item_embeddings = self.action_embedding(all_items)
        
        # Project item embeddings to hidden size if needed
        if self.item_output_projection is not None:
            item_embeddings = self.item_output_projection(item_embeddings)
        
        # Compute logits
        # [batch_size, n_actions]
        logits = tf.matmul(combined, item_embeddings, transpose_b=True)
        
        return logits
    
    def predict_next_actions(self, inputs, k=20):
        """
        Predict top-k next actions
        Args:
            inputs: input dict as in call()
            k: number of top predictions
        Returns:
            top_k_actions: [batch_size, k]
            top_k_scores: [batch_size, k]
        """
        logits = self(inputs, training=False)
        probs = tf.nn.softmax(logits, axis=-1)
        
        top_k_probs, top_k_indices = tf.nn.top_k(probs, k=k)
        
        # Convert from 0-indexed to 1-indexed actions
        top_k_actions = top_k_indices + 1
        
        return top_k_actions, top_k_probs