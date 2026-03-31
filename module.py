import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

import math
import numpy as np
from entmax import entmax_bisect

from utils import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ## BERT4Rec Modules
# * TokenEmbedding
# * PositionalEmbedding
# * LayerNorm
# * Attention
# * MultiHead Attention
# * GELU
# * PositionwiseFeedForward
# * SublayerConnection
# * Encoder

class TokenEmbedding_BERT(nn.Embedding):
    def __init__(self, vocab_size, embed_size):
        super().__init__(vocab_size, embed_size, padding_idx=0)


class PositionalEmbedding_BERT(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x):
        batch_size = x.size(0)
        return self.pe.weight.unsqueeze(0).repeat(batch_size, 1, 1)


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.weight * (x - mean) / (std + self.eps) + self.bias


class Attention(nn.Module):
    # Compute 'Scaled Dot Product Attention
    def forward(self, query, key, value, mask=None, dropout=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        #dimension of query, key and value is batch_size x head_num x max_len x (hidden_size // head_num)
        #scores: batch_size x head_num x max_len x max_len
        #return: batch_size x head_num x max_len x hidden_size(value)

        if mask is not None:
            fill_value = -1e4 if scores.dtype == torch.float16 else -1e9
            scores = scores.masked_fill(mask == 0, fill_value)

        p_attn = F.softmax(scores, dim=-1)
        if dropout is not None:
            p_attn = dropout(p_attn)

        return torch.matmul(p_attn, value), p_attn


class MultiHeadAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0

        self.d_k = d_model // h
        self.h = h

        self.linear_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.output_linear = nn.Linear(d_model, d_model)
        self.attention = Attention()

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        query, key, value = [l(x).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linear_layers, (query, key, value))]

        x, attn = self.attention(
            query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(
            batch_size, -1, self.h * self.d_k)

        return self.output_linear(x)


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = GELU()
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x):
        return self.w_2(self.dropout(self.activation(self.w_1(x))))


class SublayerConnection(nn.Module):
    #A residual connection followed by a layer norm.
    #Note for code simplicity the norm is first as opposed to last.

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        #Apply residual connection to any sublayer with the same size.
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderBlock_BERT(nn.Module):
    #Bidirectional Encoder = Transformer (self-attention)
    #Transformer = MultiHead_Attention + Feed_Forward with sublayer connection
    def __init__(self, hidden, attn_heads, feed_forward_hidden, dropout, hidden_dropout):
        #:param hidden: hidden size of transformer
        #:param attn_heads: head sizes of multi-head attention
        #:param feed_forward_hidden: feed_forward_hidden, usually 4*hidden_size
        #:param dropout: dropout rate

        super().__init__()
        self.attention = MultiHeadAttention(h=attn_heads, d_model=hidden, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model=hidden, d_ff=feed_forward_hidden, dropout=hidden_dropout)
        self.input_sublayer = SublayerConnection(size=hidden, dropout=hidden_dropout)
        self.output_sublayer = SublayerConnection(size=hidden, dropout=hidden_dropout)
        self.dropout = nn.Dropout(p=hidden_dropout)

    def forward(self, x, mask):
        # print("before tf size: ", x.size())
        x = self.input_sublayer(x, lambda _x: self.attention.forward(_x, _x, _x, mask=mask))
        x = self.output_sublayer(x, self.feed_forward)
        return self.dropout(x)


# ## SASRec Modules
# * PointWiseFeedForward
# * EncoderBlock

class PointWiseFeedForward(nn.Module):
    def __init__(self, d_model, dropout_rate, activation_fn=nn.ReLU()):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.activation = activation_fn
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        # inputs: [B, L, D] → [B, D, L]
        x = inputs.transpose(-1, -2)
        x = self.conv1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.dropout(x)
        x = x.transpose(-1, -2)  # [B, D, L] → [B, L, D]
        
        return x + inputs  # Residual connection


class EncoderBlock_SAS(nn.Module):
    def __init__(self, d_model, attn_heads, dropout, hidden_dropout):
        super().__init__()
        self.attention_layernorm = torch.nn.LayerNorm(d_model, eps=1e-8)
        self.attention_layer = torch.nn.MultiheadAttention(d_model, attn_heads, dropout)
        self.forward_layernorm = torch.nn.LayerNorm(d_model, eps=1e-8)
        self.forward_layer = PointWiseFeedForward(d_model, hidden_dropout)


    def forward(self, x, attention_mask):
        x = torch.transpose(x, 0, 1)
        Q = self.attention_layernorm(x)
        mha_outputs, _ = self.attention_layer(Q, x, x, attn_mask=attention_mask)
        x = Q + mha_outputs     
        x = torch.transpose(x, 0, 1)
        x = self.forward_layernorm(x)
        x = self.forward_layer(x)
        return x


# ## ConcatRec Modules
# * FeedForward
# * EncoderBlock

class FeedForward(torch.nn.Module):
    def __init__(self, d_model, d_hidden, dropout_rate):

        super(FeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(d_model, d_hidden, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.gelu = torch.nn.GELU()
        self.conv2 = torch.nn.Conv1d(d_hidden, d_model, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)
        

    def forward(self, inputs):        
        #conv1d/gelu
        outputs = self.dropout2(self.conv2(self.dropout1(self.gelu(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)    
        outputs += inputs
        return outputs


class EncoderBlock(nn.Module):
    def __init__(self, d_model, hidden, attn_heads, dropout, hidden_dropout):
        super().__init__()
        self.attention_layernorm = torch.nn.LayerNorm(d_model, eps=1e-8)
        self.attention_layer = torch.nn.MultiheadAttention(d_model, attn_heads, dropout)
        self.forward_layernorm = torch.nn.LayerNorm(d_model, eps=1e-8)
        self.forward_layer = FeedForward(d_model, hidden, hidden_dropout)


    def forward(self, x, key_padding_mask, attention_mask = "none"):
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(x.shape[1]).to(device)
        x = torch.transpose(x, 0, 1)
        Q = self.attention_layernorm(x)
        if attention_mask == "none":
            mha_outputs, _ = self.attention_layer(Q, x, x, key_padding_mask = key_padding_mask)
        else:
            mha_outputs, _ = self.attention_layer(Q, x, x, key_padding_mask = key_padding_mask, attn_mask = attention_mask)
        x = Q + mha_outputs     
        x = torch.transpose(x, 0, 1)
        x = self.forward_layernorm(x)
        x = self.forward_layer(x)
        return x


# ## MTST Modules
# * CLOZENWrapper
# * AddPositionEmbs
# * EncoderBlock
# * Encoder

class CLOZENWrapper(nn.Module):
    def __init__(self, size):
        super(CLOZENWrapper, self).__init__()
        self.param = nn.Parameter(torch.zeros(size))

    def forward(self):
        return self.param


class AddPositionEmbs(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super(AddPositionEmbs, self).__init__()
#         self.pos_embedding = nn.Parameter(torch.zeros(1, num_embeddings, embedding_dim))
#         init.normal_(self.pos_embedding, std=0.02)  # Initialize with normal distribution
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_embeddings, embedding_dim))
        nn.init.xavier_uniform_(self.pos_embedding)  # Initialize with Xavier uniform distribution

    def forward(self, x):
        return x + self.pos_embedding.to(device)


class MTSTEncoder(nn.Module):
    def __init__(self, dmodel, fusion_num_layers, num_layers_lst, num_heads_lst, num_ffdim_lst, hidden_dropout_lst, seq_len = 21, dropout_rate=0.1, 
                 modality_fusion=('token','style',)):
        super().__init__()
        self.dmodel = dmodel
        self.fusion_num_layers = fusion_num_layers
        self.num_layers_lst = num_layers_lst
        self.num_heads_lst = num_heads_lst
        self.num_ffddim_lst = num_ffdim_lst
        self.dropout_rate = dropout_rate
        self.hidden_dropout_lst = hidden_dropout_lst
        self.modality_fusion = modality_fusion

        self.encoders = nn.ModuleDict()
        self.num_layers_max = 0
        self.num_layers_total = {}
        
        for modality in modality_fusion:
            self.num_layers_total[modality] = self.fusion_num_layers + self.num_layers_lst[modality]
            self.encoders[modality] = nn.ModuleList([EncoderBlock(
                        d_model = self.dmodel,
                        hidden = self.num_ffddim_lst[modality],
                        attn_heads = self.num_heads_lst[modality],
                        dropout = self.dropout_rate,
                        hidden_dropout = self.hidden_dropout_lst[modality]
                    ) for lyr in range(self.num_layers_total[modality])
                ])
            if self.num_layers_max < self.num_layers_total[modality]:
                self.num_layers_max = self.num_layers_total[modality]

        self.encoder_norm = nn.LayerNorm(normalized_shape = self.dmodel)
        
        

    def create_attention_mask(self, sequence_length, share_tokens_length, key_padding_mask, mode = "fusion"):
        combined_key_padding_mask = torch.cat([key_padding_mask,torch.zeros(key_padding_mask.shape[0], share_tokens_length, dtype=torch.bool, device=device)], dim=1)
        
        token_num = share_tokens_length // sequence_length
        
        tl = sequence_length + share_tokens_length
        attention_mask = torch.zeros((tl, tl), dtype=torch.bool, device=device)
        
        #每個人有專屬token
        if mode == "first fusion":
            # seqs can see each other but not share tokens 如果共享只留這行
            attention_mask[:sequence_length, sequence_length:] = True
            # Share tokens can see their corresponding seqs but not each other
            attention_mask[sequence_length:, :] = True
            for i in range(sequence_length):
                attention_mask[sequence_length + token_num * i:sequence_length + token_num * (i + 1), i] = False
                attention_mask[sequence_length + token_num * i:sequence_length + token_num * (i + 1), sequence_length + token_num * i:sequence_length + token_num * (i + 1)] = False

        else:
            #pass
            attention_mask[:sequence_length, sequence_length:] = True
            # seqs can see each other and their corresponding share tokens
            for i in range(sequence_length):
                attention_mask[i, sequence_length + token_num * i:sequence_length + token_num * (i + 1)] = False
                      
            attention_mask[sequence_length:, :] = True
            # Share tokens can see their corresponding seqs but not each other
            for i in range(sequence_length):
                attention_mask[sequence_length + token_num * i:sequence_length + token_num * (i + 1), i] = False
                attention_mask[sequence_length + token_num * i:sequence_length + token_num * (i + 1), sequence_length + token_num * i:sequence_length + token_num * (i + 1)] = False

    
        return combined_key_padding_mask, attention_mask

        
    def forward(self, x, bottleneck, key_padding_mask):
        for lyr in range(self.num_layers_max):
            if lyr < self.num_layers_max - self.fusion_num_layers or len(self.modality_fusion) == 1:
                for modality in self.modality_fusion:
                    modality_lyr = self.num_layers_max - self.num_layers_total[modality]
                    if lyr < modality_lyr:
                        pass
                    else:
                        encoders = self.encoders[modality]
                        x[modality] = encoders[modality_lyr - lyr](x[modality], key_padding_mask)
            else:  
                bottle = []
                for modality in self.modality_fusion:
                    modality_lyr = self.num_layers_max - self.num_layers_total[modality]
                    encoders = self.encoders[modality]
                    t_mod = x[modality].shape[1]
                    in_mod = torch.cat([x[modality], bottleneck], dim=1)
                    sequence_length = x[modality].shape[1]
                    share_tokens_length = bottleneck.shape[1]
                    if lyr == self.num_layers_max - self.fusion_num_layers:
                        combined_key_padding_mask, attention_mask = self.create_attention_mask(sequence_length, share_tokens_length, key_padding_mask, mode = "first fusion")
                    else:
                        combined_key_padding_mask, attention_mask = self.create_attention_mask(sequence_length, share_tokens_length, key_padding_mask, mode = "fusion")
                    out_mod = encoders[modality_lyr - lyr](in_mod, combined_key_padding_mask, attention_mask)
                    x[modality] = out_mod[:, :t_mod]
                    bottle.append(out_mod[:, t_mod:])                      
                bottleneck = torch.mean(torch.stack(bottle, dim=-1), dim=-1)

        x_out = [x[modality] for modality in self.modality_fusion]
        x_out = torch.cat(x_out, dim=1)
        encoded = self.encoder_norm(x_out)
        return encoded
        for lyr in range(self.num_layers_max):
            if lyr < self.num_layers_max - self.fusion_num_layers or len(self.modality_fusion) == 1:
                for modality in self.modality_fusion:
                    modality_lyr = self.num_layers_max - self.num_layers_total[modality]
                    if lyr < modality_lyr:
                        pass
                    else:
                        encoders = self.encoders[modality]
                        x[modality] = encoders[modality_lyr - lyr](x[modality], key_padding_mask)
            else:  
                bottle = []
                for modality in self.modality_fusion:
                    modality_lyr = self.num_layers_max - self.num_layers_total[modality]
                    encoders = self.encoders[modality]
                    t_mod = x[modality].shape[1]
                    in_mod = torch.cat([x[modality], bottleneck], dim=1)
                    sequence_length = x[modality].shape[1]
                    share_tokens_length = bottleneck.shape[1]
                    if lyr == self.num_layers_max - self.fusion_num_layers:
                        combined_key_padding_mask, attention_mask = self.create_attention_mask(sequence_length, share_tokens_length, key_padding_mask, mode = "first fusion")
                    else:
                        combined_key_padding_mask, attention_mask = self.create_attention_mask(sequence_length, share_tokens_length, key_padding_mask, mode = "fusion")
                    out_mod = encoders[modality_lyr - lyr](in_mod, combined_key_padding_mask, attention_mask)
                    x[modality] = out_mod[:, :t_mod]
                    bottle.append(out_mod[:, t_mod:])                      
                bottleneck = torch.mean(torch.stack(bottle, dim=-1), dim=-1)

        x_out = [x[modality] for modality in self.modality_fusion]
        x_out = torch.cat(x_out, dim=1)
        encoded = self.encoder_norm(x_out)
        return encoded


# ## IntentAware Modules
# * PointWiseFeedForward
# * EncoderBlock

from entmax import entmax_bisect  # Import Entmax

class FeedForward(nn.Module):
    def __init__(self, d_model, dropout_rate, activation_fn=nn.ReLU()):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.activation = activation_fn
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, inputs): 
        x = inputs.transpose(1, 2) 
        x = self.conv1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)   
        return x


class Intent_Encoder(nn.Module):
    def __init__(self, d_model, attn_heads, dropout, hidden_dropout, alpha):
        super().__init__()
        self.entmax_alpha = alpha

        self.attention_layernorm = nn.LayerNorm(d_model, eps=1e-8)
        self.attention_layer = nn.MultiheadAttention(
            d_model, attn_heads, dropout=dropout, batch_first=True
        )

        self.forward_layernorm = nn.LayerNorm(d_model, eps=1e-8)
        self.forward_layer = FeedForward(d_model, hidden_dropout)

        self.importance_fn = nn.Linear(d_model * 2, 1)
        self.highway_fn = nn.Linear(d_model * 2, d_model)

    def forward(self, x, key_padding_mask=None):
        B, L, D = x.shape

        # causal mask: True means masked
        causal_mask = ~torch.tril(
            torch.ones((L, L), dtype=torch.bool, device=x.device)
        )

        # Self-attention 
        x_norm = self.attention_layernorm(x)
        attn_output, _ = self.attention_layer(
            x_norm, x_norm, x_norm,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask
        )
        x = x + attn_output

        # Feedforward + Highway
        x_norm = self.forward_layernorm(x)
        x_ff = self.forward_layer(x_norm)

        gate_input = torch.cat([x, x_ff], dim=-1)
        gate = torch.sigmoid(self.highway_fn(gate_input))
        x = gate * x + (1 - gate) * x_ff

        # Importance
        first_token = x[:, 0, :].unsqueeze(1).expand(-1, L, -1)
        importance_input = torch.cat([first_token, x], dim=-1)
        importance = self.importance_fn(importance_input)

        if key_padding_mask is not None:
            importance = importance.masked_fill(
                key_padding_mask.unsqueeze(-1), -9e15
            )

        if self.entmax_alpha == 1:
            gamma_prob = F.softmax(importance, dim=1)
        else:
            gamma_prob = entmax_bisect(importance, alpha=self.entmax_alpha, dim=1)

        return x, gamma_prob
