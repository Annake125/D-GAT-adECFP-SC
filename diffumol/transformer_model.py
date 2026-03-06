from transformers import AutoConfig
from transformers.models.bert.modeling_bert import BertEncoder, BertModel
import torch

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .utils.nn import (
    SiLU,
    linear,
    timestep_embedding,
)

class TransformerNetModel(nn.Module):
    """
    The full Transformer model with attention and timestep embedding.

    :param input_dims: dims of the input Tensor.
    :param output_dims: dims of the output Tensor.
    :param hidden_t_dim: dims of time embedding.
    :param dropout: the dropout probability.
    :param config/config_name: the config of PLMs.
    :param init_pretrained: bool, init whole network params with PLMs.
    :param vocab_size: the size of vocabulary
    """

    def __init__(
        self,
        input_dims,
        output_dims,
        hidden_t_dim,
        dropout=0,
        config=None,
        config_name='bert-base-uncased',
        vocab_size=None,
        init_pretrained='no',
        logits_mode=1,
        **kwargs
    ):
        super().__init__()

        if config is None:
            config = AutoConfig.from_pretrained(config_name)
            config.hidden_dropout_prob = dropout

        self.input_dims = input_dims
        self.hidden_t_dim = hidden_t_dim
        self.output_dims = output_dims
        self.dropout = dropout
        self.logits_mode = logits_mode
        self.hidden_size = config.hidden_size
        self.num_props=kwargs["num_props"]

        # Adaptive ECFP early fusion (token-level concat-project + residual)
        self.use_ecfp = kwargs.get("use_ecfp", False)
        if self.use_ecfp:
            ecfp_nBits = kwargs.get("ecfp_nBits", 2048)
            self.ecfp_nBits = ecfp_nBits
            # Input: [emb_x (hidden_size) ‖ fp_vec (nBits)] → hidden_size (residual)
            self.fingerprint_fusion = nn.Sequential(
                nn.Linear(config.hidden_size + ecfp_nBits, config.hidden_size),
                nn.Tanh(),
                nn.Linear(config.hidden_size, config.hidden_size),
            )

        # Graph embedding support
        self.use_graph = kwargs.get("use_graph", False)
        if self.use_graph:
            graph_embed_dim = kwargs.get("graph_embed_dim", 128)
            graph_embed_path = kwargs.get("graph_embed_path", None)
            # Project graph embeddings to hidden_size
            self.graph_proj = nn.Sequential(
                nn.Linear(graph_embed_dim, config.hidden_size),
                nn.Tanh(),
                nn.Linear(config.hidden_size, config.hidden_size),
            )
            # AdaLN: generate scale (gamma) and shift (beta) from graph embedding
            self.adaln_proj = nn.Linear(config.hidden_size, 2 * config.hidden_size)
            # Load precomputed graph embeddings
            if graph_embed_path is not None:
                print(f'Loading graph embeddings from {graph_embed_path}')
                graph_data = torch.load(graph_embed_path, map_location='cpu', weights_only=True)
                self.register_buffer('graph_embeddings', graph_data)
            else:
                self.graph_embeddings = None

        self.word_embedding = nn.Embedding(vocab_size, self.input_dims)
        
        if self.num_props:
            self.prop_nn = nn.Linear(self.num_props, self.input_dims) 
        
        self.lm_head = nn.Linear(self.input_dims, vocab_size)
        with th.no_grad():
            self.lm_head.weight = self.word_embedding.weight

        time_embed_dim = hidden_t_dim * 4
        self.time_embed = nn.Sequential(
            linear(hidden_t_dim, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, config.hidden_size),
        )

        if self.input_dims != config.hidden_size:
            self.input_up_proj = nn.Sequential(nn.Linear(input_dims, config.hidden_size),
                                              nn.Tanh(), nn.Linear(config.hidden_size, config.hidden_size))
        
        if init_pretrained == 'bert':
            print('initializing from pretrained bert...')
            print(config)
            temp_bert = BertModel.from_pretrained(config_name, config=config)

            self.word_embedding = temp_bert.embeddings.word_embeddings
            with th.no_grad():
                self.lm_head.weight = self.word_embedding.weight
            
            self.input_transformers = temp_bert.encoder
            self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))
            self.position_embeddings = temp_bert.embeddings.position_embeddings
            self.LayerNorm = temp_bert.embeddings.LayerNorm

            del temp_bert.embeddings
            del temp_bert.pooler

        elif init_pretrained == 'no':
            self.input_transformers = BertEncoder(config)

            self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))
            self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
            self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        else:
            assert False, "invalid type of init_pretrained"
        
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        if self.output_dims != config.hidden_size:
            self.output_down_proj = nn.Sequential(nn.Linear(config.hidden_size, config.hidden_size),
                                                nn.Tanh(), nn.Linear(config.hidden_size, self.output_dims))

        # Self-conditioning projection: projects previous x0 prediction to be added to input
        self.self_cond_proj = nn.Sequential(
            nn.Linear(input_dims, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )

    def get_embeds(self, input_ids):
        return self.word_embedding(input_ids.to(th.int64))

    def get_props(self, props):
        return self.prop_nn(props.unsqueeze(1))
    
    def get_graph_embeds(self, graph_ids):
        """
        Retrieve precomputed graph embeddings by index and project to hidden_size.
        :param graph_ids: (batch_size,) indices into the graph_embeddings buffer.
        :return: (batch_size, hidden_size)
        """
        batch_graph_embeds = self.graph_embeddings[graph_ids.long()]  # (B, graph_embed_dim)
        return self.graph_proj(batch_graph_embeds)  # (B, hidden_size)

    def get_logits(self, hidden_repr):
        if self.logits_mode == 1:
            return self.lm_head(hidden_repr)
        elif self.logits_mode == 2: 
            text_emb = hidden_repr
            emb_norm = (self.lm_head.weight ** 2).sum(-1).view(-1, 1)  
            text_emb_t = th.transpose(text_emb.view(-1, text_emb.size(-1)), 0, 1)  
            arr_norm = (text_emb ** 2).sum(-1).view(-1, 1)  # bsz*seqlen, 1
            dist = emb_norm + arr_norm.transpose(0, 1) - 2.0 * th.mm(self.lm_head.weight,
                                                                     text_emb_t)  
            scores = th.sqrt(th.clamp(dist, 0.0, np.inf)).view(emb_norm.size(0), hidden_repr.size(0),
                                                               hidden_repr.size(1)) 
            scores = -scores.permute(1, 2, 0).contiguous()
            return scores
        else:
            raise NotImplementedError


    def forward(self, x, timesteps, self_conditions=None, graph_ids=None, fp_vecs=None, **kwargs):
        """
        Apply the model to an input batch.

        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param self_conditions: an [N x C x ...] Tensor of previous x0 prediction for self-conditioning.
        :param graph_ids: (N,) indices for looking up precomputed graph embeddings (optional).
        :param fp_vecs: (N, nBits) adaptive ECFP fingerprint vectors (optional).
                        Fused into token embeddings via concat-project + residual (early fusion).
        :return: an [N x C x ...] Tensor of outputs.
        """
        emb_t = self.time_embed(timestep_embedding(timesteps, self.hidden_t_dim))

        if self.input_dims != self.hidden_size:
            emb_x = self.input_up_proj(x)
        else:
            emb_x = x

        # Self-conditioning: add projected previous prediction to input embedding
        if self_conditions is not None:
            emb_x = emb_x + self.self_cond_proj(self_conditions)

        # ── ECFP early fusion ──────────────────────────────────────────────────
        # 在token嵌入层做拼接-投影-残差融合（早期融合，改的是emb_x本身）
        # fp_vecs: (B, nBits) → expand to (B, L, nBits) → cat with emb_x → project → residual
        if self.use_ecfp and fp_vecs is not None:
            seq_length_ecfp = x.size(1)
            fp_expand = fp_vecs.unsqueeze(1).expand(-1, seq_length_ecfp, -1).to(emb_x.dtype)
            emb_x = emb_x + self.fingerprint_fusion(th.cat([emb_x, fp_expand], dim=-1))
        # ───────────────────────────────────────────────────────────────────────

        seq_length = x.size(1)
        position_ids = self.position_ids[:, : seq_length ]

        # Graph-conditioned AdaLN fusion
        if self.use_graph and graph_ids is not None and self.graph_embeddings is not None:
            h_g = self.get_graph_embeds(graph_ids)  # (B, hidden_size)
            adaln_params = self.adaln_proj(h_g)  # (B, 2 * hidden_size)
            gamma = adaln_params[:, :self.hidden_size].unsqueeze(1)  # (B, 1, hidden_size)
            beta = adaln_params[:, self.hidden_size:].unsqueeze(1)   # (B, 1, hidden_size)

            emb_inputs = self.position_embeddings(position_ids) + emb_x + emb_t.unsqueeze(1).expand(-1, seq_length, -1)
            emb_inputs = self.LayerNorm(emb_inputs)
            emb_inputs = emb_inputs * (1 + gamma) + beta  # AdaLN: scale and shift
            emb_inputs = self.dropout(emb_inputs)
        else:
            emb_inputs = self.position_embeddings(position_ids) + emb_x + emb_t.unsqueeze(1).expand(-1, seq_length, -1)
            emb_inputs = self.dropout(self.LayerNorm(emb_inputs))

        input_trans_hidden_states = self.input_transformers(emb_inputs).last_hidden_state
        
        if self.output_dims != self.hidden_size:
            h = self.output_down_proj(input_trans_hidden_states)
        else:
            h = input_trans_hidden_states
        h = h.type(x.dtype)
        return h