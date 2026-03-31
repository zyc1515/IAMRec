import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

from functools import partial

import math
import numpy as np

from module import *
from utils import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


"""
# Bert4Rec
* use only token
* have added clozen
"""

class Bert4Rec(nn.Module):
    def __init__(self, args):
        super(Bert4Rec, self).__init__()
        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.n_layers = args.transformer_num_blocks
        self.heads = args.transformer_num_heads
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.output_dim = args.output_dimension

        ##########Embeddings##########
        #Token Embeddings
        self.token = TokenEmbedding_BERT(vocab_size = self.num_items+2, embed_size=self.input_dim)
        #Position Embeddings(+CLOZEN)
        self.pos_emb = PositionalEmbedding_BERT(max_len = self.max_len+1, d_model = self.input_dim)
        ##########DropoutLayer##########
        self.emb_dropout = nn.Dropout(p=self.hidden_dropout)
        ##########Transformer##########
        self.encoder_token = nn.ModuleList([EncoderBlock_BERT(self.input_dim, self.heads, 4*self.input_dim, self.dropout, self.hidden_dropout) for _ in range(self.n_layers)])
  
        ##########Linear Out or MLP out##########
        #Linear
        #token
        self.representation_linear = nn.Linear(self.input_dim, self.output_dim)

                    

    def forward(self, seqs, seqs_all, mode):

        # x's dimension: batch_size x max_len
        # 當元素大於 0 時為 True，否則為 False
        mask = (seqs > 0).unsqueeze(1).repeat(1, seqs.size(1), 1).unsqueeze(1)


        #########token module##########
        token_emb = self.token(seqs)     
        x_1 = token_emb + self.pos_emb(seqs)
        #dropout
        x_1 = self.emb_dropout(x_1)
        for transformer in self.encoder_token:
            x_1 = transformer.forward(x_1, mask)
        x_1 = self.representation_linear(x_1)
        final_emb = x_1[:,-1,:].unsqueeze(1)
        
        return final_emb
  

###############################################################################
# # SASRec
# * causal mask

class SASRec(torch.nn.Module):
    def __init__(self, args):
        super(SASRec, self).__init__()

        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.n_layers = args.transformer_num_blocks
        self.heads = args.transformer_num_heads
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.output_dim = args.output_dimension
    
        # https://stackoverflow.com/questions/42704283/adding-l1-l2-regularization-in-pytorch
        self.token = torch.nn.Embedding(self.num_items+2, self.input_dim, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(self.max_len+1, self.input_dim, padding_idx=0)
        ##########Transformer##########
        self.encoder_token = nn.ModuleList([EncoderBlock_SAS(self.input_dim, self.heads, self.dropout, self.hidden_dropout) for _ in range(self.n_layers)])
        self.last_layernorm = torch.nn.LayerNorm(self.input_dim, eps=1e-8)
        ##########Linear Out or MLP out##########
        #Linear
        #token
        self.representation_linear = nn.Linear(self.input_dim, self.output_dim)


    def log2feats(self, log_seqs): # TODO: fp64 and int64 as default in python, trim?
        seqs = self.token(log_seqs.clone().detach().to(dtype=torch.long, device=device))
        
        #這行代碼將嵌入向量 seqs 乘以 self.item_emb.embedding_dim 的平方根。這樣做的目的是縮放嵌入向量，通常在使用嵌入層時會這樣做，以確保嵌入的方差合適。
        seqs *= self.token.embedding_dim ** 0.5
        poss = torch.arange(1, log_seqs.shape[1] + 1, device=device).unsqueeze(0).repeat(log_seqs.shape[0], 1)
        poss *= (log_seqs != 0)
        seqs += self.pos_emb(poss.clone().detach().to(dtype=torch.long, device=device))
        
        #masking
        tl = seqs.shape[1] # time dim len for enforce causality
        #這行代碼創建一個下三角全1矩陣，通過 torch.tril 創建，再通過 ~ 取反，得到一個上三角矩陣，用於掩碼未來的時間步。在注意力機制中，這個掩碼確保模型只能關注到當前時間步及之前的時間步，而不能看到未來的信息。
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=device))

        for transformer in self.encoder_token:
            seqs = transformer.forward(seqs, attention_mask)

        log_feats = self.last_layernorm(seqs) # (U, T, C) -> (U, -1, C)

        return log_feats
    


    def forward(self, seqs, seqs_all, mode):
        log_feats = self.log2feats(seqs)
        log_feats = self.representation_linear(log_feats)
        final_emb = log_feats[:,-1,:].unsqueeze(1)

        return final_emb


###############################################################################
# # Bert4RecPlus

class Bert4RecPlus(nn.Module):
    def __init__(self, args):
        super(Bert4RecPlus, self).__init__()
        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.n_layers = args.transformer_num_blocks
        self.heads = args.transformer_num_heads
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        
        ##########Settings########
        self.use_token = args.use_token
        self.use_image = args.use_image
        self.use_text = args.use_text
        self.use_price = args.use_price
        self.use_saleprice = args.use_saleprice
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.hidden_dim = args.hidden_dimension
        self.output_dim = args.output_dimension
        #512_原來
        self.image_dim = args.image_dimension
        #4096
        self.text_dim = args.text_dimension
        
        ##########Embedding & Dimension##########
        self.d_model = 0
        if self.use_token:
            self.token = TokenEmbedding_BERT(vocab_size = self.num_items+2, embed_size=self.input_dim)
            self.d_model += self.input_dim
        if self.use_image:
            if self.image_dim != self.input_dim:
                self.image_embedding_layer = nn.Linear(self.image_dim, self.input_dim)
            self.d_model += self.input_dim
        if self.use_text:
            if self.text_dim != self.input_dim:
                self.text_embedding_layer = nn.Linear(self.text_dim, self.input_dim)
            self.d_model += self.input_dim
            
            if args.text_embedding_len != 1:
                #gatetext_emb
                self.gate_text = nn.Linear(self.text_dim*(args.text_embedding_len-1), args.text_embedding_len-1)
                self.softmax_text = nn.Softmax(dim = -1)
                self.gates_text = None
                if self.text_dim != self.input_dim:
                    self.prompt_embedding_layer = nn.Linear(self.text_dim, self.input_dim)
                self.d_model += self.input_dim
 
        if self.use_saleprice:
            self.d_model += self.input_dim
            

        #Position Embeddings(+CLOZEN)
        self.pos_emb = PositionalEmbedding_BERT(max_len = self.max_len+1, d_model = self.d_model)
        ##########DropoutLayer##########
        self.emb_dropout = nn.Dropout(p=self.hidden_dropout)
        ##########Transformer##########
        self.encoder_token = nn.ModuleList([EncoderBlock_BERT(self.d_model, self.heads, 4*self.d_model, self.dropout, self.hidden_dropout) for _ in range(self.n_layers)])
  
        ##########Linear Out or MLP out##########
        #Linear
        #token
        self.representation_linear = nn.Linear(self.d_model, self.output_dim)
          
                    
   
    def forward(self, seqs, seqs_all, mode):

        # x's dimension: batch_size x max_len
        # 當元素大於 0 時為 True，否則為 False
        mask = (seqs > 0).unsqueeze(1).repeat(1, seqs.size(1), 1).unsqueeze(1)


        #########embedding module##########
        seqs_all = seqs_all.to(device)
        
        #Concat Features
        feature_list = []
        
        if self.use_token:
            token_emb = self.token(seqs.clone().detach().to(dtype=torch.long, device=device))
            feature_list.append(token_emb)
        if self.use_image:
            if self.image_dim != self.input_dim:
                image_emb = self.image_embedding_layer(seqs_all[:,:,0:self.image_dim])
            else:
                image_emb = seqs_all[:,:,0:self.image_dim]
            feature_list.append(image_emb)
        if self.use_text:
            if self.args.text_embedding_len != 1:
                #t&d
                if self.use_image:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim]
                else:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,0:self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,0:self.text_dim]
                feature_list.append(text_emb)
                #prompt
                # 拼接所有 text embedding
                text_embeddings = []

                # 將不同的 text embedding 拼接到一起
                for i in range(1, self.args.text_embedding_len):
                    if self.use_image:
                        text_emb = seqs_all[:, :, self.image_dim + i * self.text_dim: self.image_dim + (i + 1) * self.text_dim]
                    else:
                        text_emb = seqs_all[:, :, i * self.text_dim: (i + 1) * self.text_dim]
                    text_embeddings.append(text_emb)

                # 拼接 text embedding 在維度 2 上
                text_concat = torch.cat(text_embeddings, dim=2)  # (batch_size, seq_len, text_dim * text_embedding_len)

                # 通过 gating 計算 gate 權重
                gates = self.gate_text(text_concat)  # (batch_size, seq_len, text_embedding_len)
                gates = self.softmax_text(gates)     # 使用 softmax 計算  embedding 的權重
                self.gates_text = gates

                # 根據 gates 權重應用加權 sum 或者 gating 操作
                weighted_text_embeddings = []
                for i in range(self.args.text_embedding_len-1):
                    text_emb = text_embeddings[i] * gates[:, :, i:i+1]  # 乘以對應的 gate 權重
                    weighted_text_embeddings.append(text_emb)

                # 將加權後的 text embeddings 相加
                if self.text_dim != self.input_dim:
                    prompt_emb = self.prompt_embedding_layer(torch.sum(torch.stack(weighted_text_embeddings, dim=2), dim=2))
                else:
                    prompt_emb = torch.sum(torch.stack(weighted_text_embeddings, dim=2), dim=2)  # (batch_size, seq_len, text_dim)

                feature_list.append(prompt_emb)
            
            else:            
                if self.use_image:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim]
                else:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,0:self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,0:self.text_dim]
                feature_list.append(text_emb)

        if self.use_saleprice:  
            saleprice_emb = seqs_all[:,:,-1].unsqueeze(-1).type(torch.FloatTensor).to(device).expand(-1, -1, self.input_dim)
            feature_list.append(saleprice_emb)
            
        # 所有embedding在最後一維連接
        x_1 = torch.cat(feature_list, dim=2)
        
    
        x_1 = x_1 + self.pos_emb(seqs)
        #dropout
        x_1 = self.emb_dropout(x_1)
        for transformer in self.encoder_token:
            x_1 = transformer.forward(x_1, mask)
        x_1 = self.representation_linear(x_1)
        final_emb = x_1[:,-1,:].unsqueeze(1)
        
        return final_emb
  

###############################################################################
# # SASRecPlus

class SASRecPlus(nn.Module):
    def __init__(self, args):
        super(SASRecPlus, self).__init__()
        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.n_layers = args.transformer_num_blocks
        self.heads = args.transformer_num_heads
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        
        ##########Settings########
        self.use_token = args.use_token
        self.use_image = args.use_image
        self.use_text = args.use_text
        self.use_price = args.use_price
        self.use_saleprice = args.use_saleprice
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.hidden_dim = args.hidden_dimension
        self.output_dim = args.output_dimension
        #512_原來
        self.image_dim = args.image_dimension
        #4096
        self.text_dim = args.text_dimension
        
        
        ##########Embedding & Dimension##########
        self.d_model = 0
        if self.use_token:
            self.token = torch.nn.Embedding(self.num_items+2, self.input_dim, padding_idx=0)
            self.d_model += self.input_dim
        if self.use_image:
            if self.image_dim != self.input_dim:
                self.image_embedding_layer = nn.Linear(self.image_dim, self.input_dim)
            self.d_model += self.input_dim
        if self.use_text:
            if self.text_dim != self.input_dim:
                self.text_embedding_layer = nn.Linear(self.text_dim, self.input_dim)
            self.d_model += self.input_dim
            
            if args.text_embedding_len != 1:
                #gatetext_emb
                self.gate_text = nn.Linear(self.text_dim*(args.text_embedding_len-1), args.text_embedding_len-1)
                self.softmax_text = nn.Softmax(dim = -1)
                self.gates_text = None
                if self.text_dim != self.input_dim:
                    self.prompt_embedding_layer = nn.Linear(self.text_dim, self.input_dim)
                self.d_model += self.input_dim
 
        if self.use_saleprice:
            self.d_model += self.input_dim
            

        self.pos_emb = torch.nn.Embedding(self.max_len+1, self.d_model, padding_idx=0)
        ##########Transformer##########
        self.encoder_token = nn.ModuleList([EncoderBlock_SAS(self.d_model, self.heads, self.dropout, self.hidden_dropout) for _ in range(self.n_layers)])
        self.last_layernorm = torch.nn.LayerNorm(self.d_model, eps=1e-8)
        ##########Linear Out or MLP out##########
        #Linear
        #token
        self.representation_linear = nn.Linear(self.d_model, self.output_dim)
        
    def log2feats(self, log_seqs, seqs): # TODO: fp64 and int64 as default in python, trim?

        poss = torch.arange(1, log_seqs.shape[1]+1, device=device).unsqueeze(0).repeat(log_seqs.shape[0], 1)
        poss *= (log_seqs != 0)
        seqs = seqs.to(device) + self.pos_emb(poss.clone().detach().to(dtype=torch.long, device=device))
        
        #masking
        tl = seqs.shape[1] # time dim len for enforce causality
        #這行代碼創建一個下三角全1矩陣，通過 torch.tril 創建，再通過 ~ 取反，得到一個上三角矩陣，用於掩碼未來的時間步。在注意力機制中，這個掩碼確保模型只能關注到當前時間步及之前的時間步，而不能看到未來的信息。
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=device))

        for transformer in self.encoder_token:
            seqs = transformer.forward(seqs, attention_mask)

        log_feats = self.last_layernorm(seqs) # (U, T, C) -> (U, -1, C)

        return log_feats
    


    def forward(self, seqs, seqs_all, mode):

        # x's dimension: batch_size x max_len
        # 當元素大於 0 時為 True，否則為 False
        mask = (seqs > 0).unsqueeze(1).repeat(1, seqs.size(1), 1).unsqueeze(1)


        #########embedding module##########
        seqs_all = seqs_all.to(device)
        
        #Concat Features
        feature_list = []
        
        if self.use_token:
            token_emb = self.token(seqs.clone().detach().to(dtype=torch.long, device=device))
            token_emb *= self.token.embedding_dim ** 0.5
            feature_list.append(token_emb)
        if self.use_image:
            if self.image_dim != self.input_dim:
                image_emb = self.image_embedding_layer(seqs_all[:,:,0:self.image_dim])
            else:
                image_emb = seqs_all[:,:,0:self.image_dim]
            feature_list.append(image_emb)
        if self.use_text:
            if self.args.text_embedding_len != 1:
                #t&d
                if self.use_image:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim]
                else:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,0:self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,0:self.text_dim]
                feature_list.append(text_emb)
                #prompt
                # 拼接所有 text embedding
                text_embeddings = []

                # 將不同的 text embedding 拼接到一起
                for i in range(1, self.args.text_embedding_len):
                    if self.use_image:
                        text_emb = seqs_all[:, :, self.image_dim + i * self.text_dim: self.image_dim + (i + 1) * self.text_dim]
                    else:
                        text_emb = seqs_all[:, :, i * self.text_dim: (i + 1) * self.text_dim]
                    text_embeddings.append(text_emb)

                # 拼接 text embedding 在維度 2 上
                text_concat = torch.cat(text_embeddings, dim=2)  # (batch_size, seq_len, text_dim * text_embedding_len)

                # 通过 gating 計算 gate 權重
                gates = self.gate_text(text_concat)  # (batch_size, seq_len, text_embedding_len)
                gates = self.softmax_text(gates)     # 使用 softmax 計算  embedding 的權重
                self.gates_text = gates

                # 根據 gates 權重應用加權 sum 或者 gating 操作
                weighted_text_embeddings = []
                for i in range(self.args.text_embedding_len-1):
                    text_emb = text_embeddings[i] * gates[:, :, i:i+1]  # 乘以對應的 gate 權重
                    weighted_text_embeddings.append(text_emb)

                # 將加權後的 text embeddings 相加
                if self.text_dim != self.input_dim:
                    prompt_emb = self.prompt_embedding_layer(torch.sum(torch.stack(weighted_text_embeddings, dim=2), dim=2))
                else:
                    prompt_emb = torch.sum(torch.stack(weighted_text_embeddings, dim=2), dim=2)  # (batch_size, seq_len, text_dim)

                feature_list.append(prompt_emb)
            
            else:            
                if self.use_image:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim]
                else:
                    if self.text_dim != self.input_dim:
                        text_emb = self.text_embedding_layer(seqs_all[:,:,0:self.text_dim])
                    else:
                        text_emb = seqs_all[:,:,0:self.text_dim]
                feature_list.append(text_emb)

        if self.use_saleprice:  
            saleprice_emb = seqs_all[:,:,-1].unsqueeze(-1).type(torch.FloatTensor).to(device).expand(-1, -1, self.input_dim)

            feature_list.append(saleprice_emb)
            
        # 所有embedding在最後一維連接
        x_1 = torch.cat(feature_list, dim=2)
        

        
        log_feats = self.log2feats(seqs, x_1)
        log_feats = self.representation_linear(log_feats)
        final_emb = log_feats[:,-1,:].unsqueeze(1)
        
        return final_emb


###############################################################################
# # MTSTRec
# * deal with different features (seperate)
# * causal mask
# * multi-type encoder
# * using bottle neck share information
# * gating features

class MTSTRec(nn.Module):
    def __init__(self, args):
        super(MTSTRec, self).__init__()
        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        
        #for mtstfusion
        self.fusion_num_blocks = args.fusion_num_blocks
        self.num_latent = args.num_latent
        
        ##########Settings########
        self.use_token = args.use_token
        self.use_image = args.use_image
        self.use_text = args.use_text
        self.use_price = args.use_price or args.use_price_pr
        self.use_saleprice = args.use_saleprice or args.use_saleprice_pr
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.hidden_dim = args.hidden_dimension
        self.output_dim = args.output_dimension
        #512_原來
        self.image_dim = args.image_dimension
        #4096
        self.text_dim = args.text_dimension

        ##########MTST Fusion##########
        self.modality_fusion = []
        self.num_blocks_lst = {}
        self.num_heads_lst = {}
        self.hidden_dimension_lst = {}
        self.hidden_dropout_lst = {}
        


        
        if self.use_token:
            self.token = torch.nn.Embedding(self.num_items+2, self.input_dim, padding_idx=0)
            self.modality_fusion.append('token')
            self.num_blocks_lst['token'] = args.token_num_blocks
            self.num_heads_lst['token'] = args.token_num_heads
            self.hidden_dimension_lst['token'] = args.token_hidden_dimension
            self.hidden_dropout_lst['token'] = self.hidden_dropout
            self.representation_linear_token = nn.Linear(self.input_dim, self.output_dim)

        if self.use_image:
            if self.image_dim != self.input_dim:
                self.image_embedding_layer = nn.Linear(self.image_dim, self.input_dim)
            self.modality_fusion.append('image')
            self.num_blocks_lst['image'] = args.image_num_blocks
            self.num_heads_lst['image'] = args.image_num_heads
            self.hidden_dimension_lst['image'] = args.image_hidden_dimension
            self.hidden_dropout_lst['image'] = args.image_hidden_dropout
            self.representation_linear_image = nn.Linear(self.input_dim, self.output_dim)


        if self.use_text:
            if self.text_dim != self.input_dim:
                self.text_embedding_layer = nn.Linear(self.text_dim, self.input_dim)
            self.modality_fusion.append('text')
            self.num_blocks_lst['text'] = args.text_num_blocks
            self.num_heads_lst['text'] = args.text_num_heads
            self.hidden_dimension_lst['text'] = args.text_hidden_dimension
            self.hidden_dropout_lst['text'] = args.text_hidden_dropout
            self.representation_linear_text = nn.Linear(self.input_dim, self.output_dim)
         
        if self.use_price:
            self.modality_fusion.append('price')
            self.num_blocks_lst['price'] = args.price_num_blocks
            self.num_heads_lst['price'] = args.price_num_heads
            self.hidden_dimension_lst['price'] = args.price_hidden_dimension
            self.hidden_dropout_lst['price'] = args.price_hidden_dropout
            self.representation_linear_price = nn.Linear(self.input_dim, 1)
            self.price = torch.nn.Embedding(self.num_items+2, self.input_dim, padding_idx=0)

        
        if self.use_saleprice:
            self.modality_fusion.append('saleprice')
            self.num_blocks_lst['saleprice'] = args.saleprice_num_blocks
            self.num_heads_lst['saleprice'] = args.saleprice_num_heads
            self.hidden_dimension_lst['saleprice'] = args.saleprice_hidden_dimension
            self.hidden_dropout_lst['saleprice'] = args.saleprice_hidden_dropout
            self.representation_linear_saleprice = nn.Linear(self.input_dim, 1)
            self.saleprice = torch.nn.Embedding(self.num_items+2, self.input_dim, padding_idx=0)



            
        #clozen
        self.clozen = nn.ModuleDict()
        for modality in self.modality_fusion:
            self.clozen[modality] = CLOZENWrapper((1, 1, self.input_dim))
            
        #position
        self.pos_emb = nn.ModuleDict()
        for modality in self.modality_fusion:
            self.pos_emb[modality] = AddPositionEmbs(self.max_len+1, self.input_dim)
            
        #一人bottlenum個的bottleneck
        bottleneck_num = 1
        self.bottleneck = nn.Parameter(torch.zeros(1, (self.max_len+1)*bottleneck_num, self.input_dim))
        nn.init.xavier_uniform_(self.bottleneck)
        
        
        self.fusionencoder = MTSTEncoder(
            dmodel = self.input_dim,
            fusion_num_layers = self.fusion_num_blocks,
            num_layers_lst = self.num_blocks_lst,
            num_heads_lst = self.num_heads_lst,
            num_ffdim_lst = self.hidden_dimension_lst,
            hidden_dropout_lst = self.hidden_dropout_lst,
            seq_len = self.max_len+1,
            dropout_rate = self.dropout,
            modality_fusion = self.modality_fusion
        )


    def temporal_encode(self, x, modality): # shape = (bs, 20, 512)
        temporal_dims = x.shape[1]
        clozen = self.clozen[modality]().expand(x.shape[0], -1, -1)
        x = torch.cat([x, clozen], dim=1)
        x = self.pos_emb[modality](x)
        return x, temporal_dims
    
            
    
    def forward(self, seqs, seqs_all, mode):
        seqs_all = seqs_all.to(device)

        
        #x[modality]
        x = {}
        if self.use_token:
            x['token'] = self.token(seqs.clone().detach().to(dtype=torch.long, device=device))

        if self.use_image:
            if self.image_dim != self.input_dim:
                x['image'] = self.image_embedding_layer(seqs_all[:,:,0:self.image_dim])
            else:
                x['image'] = seqs_all[:,:,0:self.image_dim]
              
                    
        if self.use_text:
            if self.use_image:
                if self.text_dim != self.input_dim:
                    x['text'] = self.text_embedding_layer(seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim])
                else:
                    x['text'] = seqs_all[:,:,self.image_dim:self.image_dim + self.text_dim]
            else:
                if self.text_dim != self.input_dim:
                    x['text'] = self.text_embedding_layer(seqs_all[:,:,0:self.text_dim])
                else:
                    x['text'] = seqs_all[:,:,0:self.text_dim]

        if self.use_price:
            if self.use_saleprice:
                x['price'] = seqs_all[:,:,-2].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
            else:
                x['price'] = seqs_all[:,:,-1].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)

        if self.use_saleprice:
            x['saleprice'] = seqs_all[:,:,-1].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)


        #Add CLOZEN & POSITION
        temporal_dims = {}
        for modality in self.modality_fusion:
            x[modality], temporal_dims[modality] = self.temporal_encode(x[modality], modality)
            
        # Create key_padding_mask for the original seqs
        key_padding_mask = seqs == self.pad_id
        # Add a column of False to accommodate the new cloze token
        key_padding_mask = torch.cat([key_padding_mask, torch.zeros(seqs.shape[0], 1, dtype=torch.bool, device=device)], dim=1)


        bottleneck = self.bottleneck.expand(seqs.shape[0], -1, -1)
 
        x = self.fusionencoder(x, bottleneck, key_padding_mask) #torch.Size([64, 63, 512])
        
        #representation_dim
        x_out = {}
        counter =  0
        
        for modality in self.modality_fusion:
            x_out[modality] = x[:, counter+temporal_dims[modality]:counter+temporal_dims[modality]+1, :] #torch.Size([64, 21, 512])
            counter += temporal_dims[modality] + 1   
            

        for modality in self.modality_fusion:
            if modality == "token":
                x_out[modality] = self.representation_linear_token(x_out[modality])
            elif modality == "image":
                x_out[modality] = self.representation_linear_image(x_out[modality])
            elif modality == "text":
                x_out[modality] = self.representation_linear_text(x_out[modality])
            elif modality == "price":
                x_out[modality] = self.representation_linear_price(x_out[modality])
            elif modality == "saleprice":
                x_out[modality] = self.representation_linear_saleprice(x_out[modality])
    
        tran_out = torch.cat([x_out[mod] for mod in self.modality_fusion], dim=2)        
            
        final_emb = tran_out
        
        return final_emb


    
###################################################################
#MiaSRec
class MiaSRec(torch.nn.Module):
    def __init__(self, args):
        super(MiaSRec, self).__init__()
        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.n_layers = args.transformer_num_blocks
        self.heads = args.transformer_num_heads
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        self.alpha = 1.5
        
        ##########Settings########
        self.use_token = args.use_token
        self.use_image = args.use_image
        self.use_text = args.use_text
        self.use_LLM = args.use_LLM
        self.use_price = args.use_price or args.use_price_pr
        self.use_saleprice = args.use_saleprice or args.use_saleprice_pr
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.hidden_dim = args.hidden_dimension
        self.output_dim = args.output_dimension
        #512_原來
        self.image_dim = args.image_dimension
        #4096
        self.text_dim = args.text_dimension
        self.LLM_dim = args.LLM_dimension

        ##########Embedding & Dimension##########
        self.d_model = 0
        if self.use_token:
            self.token = torch.nn.Embedding(self.num_items+2, self.input_dim, padding_idx=0)
            self.d_model += self.input_dim
        if self.use_image:
            if self.image_dim != self.input_dim:
                self.image_embedding_layer = nn.Linear(self.image_dim, self.input_dim)
            self.d_model += self.input_dim
        if self.use_text:
            if self.text_dim != self.input_dim:
                self.text_embedding_layer = nn.Linear(self.text_dim, self.input_dim)
            self.d_model += self.input_dim
        if self.use_LLM:
            if self.LLM_dim != self.input_dim:
                self.LLM_embedding_layer = nn.Linear(self.LLM_dim, self.input_dim)
            self.d_model += self.input_dim
        if self.use_price:
            self.d_model += self.input_dim
        if self.use_saleprice:
            self.d_model += self.input_dim
        
        
        #position(+clozen)
        
        self.pos_emb = torch.nn.Embedding(self.max_len+1, self.d_model, padding_idx=0)
        self.repeat_emb = torch.nn.Embedding(self.max_len+1, self.d_model, padding_idx=0)
        
        
        self.encoder_token = nn.ModuleList([Intent_Encoder(self.d_model, self.heads, self.dropout, self.hidden_dropout, self.alpha) for _ in range(self.n_layers)])
        self.representation_linear = nn.Linear(self.d_model, self.output_dim)
        
    def log2feats(self, log_seqs, key_padding_mask, seqs):
    

        poss = torch.arange(log_seqs.shape[1], device=log_seqs.device).unsqueeze(0).repeat(log_seqs.shape[0], 1)
        poss *= (key_padding_mask==False) # mask padded positions
        log_seqs = log_seqs + self.pos_emb(poss.clone().detach().to(dtype=torch.long))

        # Repeat embedding
        is_repeat = torch.zeros_like(seqs, dtype=torch.long)

        for i in range(seqs.shape[0]):
            unique_items, inverse_indices, counts = torch.unique(seqs[i], return_inverse=True, return_counts=True)
            freq_per_token = counts[inverse_indices]  # shape: [L]
            is_repeat[i] = (freq_per_token > 1).long()

        is_repeat *= (key_padding_mask == False).long()

        log_seqs = log_seqs + self.repeat_emb(is_repeat.clone().detach().to(dtype=torch.long))

        return log_seqs


    


    def forward(self, seqs, seqs_all):

        #########embedding module##########
        seqs_all = seqs_all.to(device)
        
        #Concat Features
        feature_list = []
        emb_size = 0
        
        if self.use_token:
            token_emb = self.token(seqs.clone().detach().to(dtype=torch.long, device=device))
            feature_list.append(token_emb)
        
        if self.use_image:
            if self.image_dim != self.input_dim:
                image_emb = self.image_embedding_layer(seqs_all[:,:,0:self.image_dim])
            else:
                image_emb = seqs_all[:,:,0:self.image_dim]
            feature_list.append(image_emb)
            emb_size += self.image_dim

        if self.use_text:
            if self.text_dim != self.input_dim:
                text_emb = self.text_embedding_layer(seqs_all[:,:,emb_size:emb_size + self.text_dim])
            else:
                text_emb = seqs_all[:,:,emb_size:emb_size + self.text_dim]
            feature_list.append(text_emb)
            emb_size += self.text_dim

        if self.use_LLM:
            if self.LLM_dim != self.input_dim:
                LLM_emb = self.text_embedding_layer(seqs_all[:,:,emb_size:emb_size + self.LLM_dim])
            else:
                LLM_emb = seqs_all[:,:,emb_size:emb_size + self.LLM_dim]
            feature_list.append(LLM_emb)
            emb_size += self.LLM_dim

        if self.use_price:
            if self.use_saleprice:
                price_emb = seqs_all[:,:,-2].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
                feature_list.append(price_emb)
            else:
                price_emb = seqs_all[:,:,-1].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
                feature_list.append(price_emb)
        
        if self.use_saleprice:
            saleprice_emb = seqs_all[:,:,-1].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
            feature_list.append(saleprice_emb)
            
        # 所有embedding在最後一維連接
        x_1 = torch.cat(feature_list, dim=2)
        
        reversed_seqs = torch.zeros_like(seqs)
        reversed_x_1 = torch.zeros_like(x_1)

        seqs = torch.flip(seqs, dims=[1])
        x_1 = torch.flip(x_1, dims=[1])


        mask = (seqs != self.pad_id).unsqueeze(-1)
        sum_x = (x_1 * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        mean_emb = (sum_x / lengths).unsqueeze(1)
        x_1 = torch.cat([mean_emb, x_1], dim=1)

        mean_token_id = torch.ones_like(seqs[:, 0]).unsqueeze(1)
        seqs = torch.cat([mean_token_id, seqs], dim=1)
        seqs[:, 0] = self.num_items+100

        # Create key_padding_mask for the original seqs
        key_padding_mask = (seqs == self.pad_id)

        x_1 = self.log2feats(x_1, key_padding_mask, seqs)

        #Encoder
        for transformer in self.encoder_token:
            x_1, importance_alpha = transformer.forward(x_1, key_padding_mask)


        x_1 = self.representation_linear(x_1)  # [B, L+1, D]

        final_emb = x_1 * importance_alpha.to(torch.float)

        output_mask = (importance_alpha == 0)
        seqs[output_mask[:,:,0]] = self.pad_id

        final_emb = F.normalize(final_emb, dim=2)

        return seqs, final_emb


###################################################################
#IAMRec
class Ours(torch.nn.Module):
    def __init__(self, args):
        super(Ours, self).__init__()
        self.args = args
        self.max_len = args.max_len
        self.num_items = args.num_items
        self.n_layers = args.transformer_num_blocks
        self.heads = args.transformer_num_heads
        self.dropout = args.transformer_dropout
        self.hidden_dropout = args.transformer_hidden_dropout
        self.pad_id = 0
        self.alpha = args.alpha
        self.fusion_num_heads = args.fusion_num_heads
        self.fusion_dropout = args.fusion_dropout
        
        ##########Settings########
        self.use_token = args.use_token
        self.use_image = args.use_image
        self.use_text = args.use_text
        self.use_LLM = args.use_LLM
        self.use_price = args.use_price or args.use_price_pr
        self.use_saleprice = args.use_saleprice or args.use_saleprice_pr
        
        ##########Dimension#######
        #512(token)
        self.input_dim = args.input_dimension
        self.hidden_dim = args.hidden_dimension
        self.output_dim = args.output_dimension
        self.image_dim = args.image_dimension
        #4096
        self.text_dim = args.text_dimension
        self.LLM_dim = args.LLM_dimension
        self.text_scale = nn.Parameter(torch.tensor(1.5))
        self.LLM_scale = nn.Parameter(torch.tensor(1.5))
        self.image_scale = nn.Parameter(torch.tensor(1.5))

        self.beta_raw = nn.Parameter(torch.tensor(-2.2, dtype=torch.float32))
        if args.dataset != 'hm':
            self.gamma_bro_raw = nn.Parameter(torch.tensor(-3.0))
        self.gamma_pur_raw = nn.Parameter(torch.tensor(-3.0))
        self.pop_len_w = nn.Parameter(torch.tensor(0.0))
        
        ##########Embedding & Dimension##########
        if self.use_token:
            self.token = torch.nn.Embedding(self.num_items+101, self.input_dim, padding_idx=0)
            self.token_n_layers = args.token_num_blocks
            self.token_num_heads = args.token_num_heads
            self.token_dropout = args.token_dropout
            self.token_hidden_dropout = args.token_hidden_dropout
            self.encoder_token= nn.ModuleList([Intent_Encoder(self.input_dim, self.token_num_heads, self.token_dropout, self.token_hidden_dropout, 1) for _ in range(self.token_n_layers)])
        
        if self.use_text:
            if self.text_dim != self.input_dim:
                self.text_proj = nn.Linear(self.text_dim, self.input_dim)
            self.text_n_layers = args.text_num_blocks
            self.text_num_heads = args.text_num_heads
            self.text_dropout = args.text_dropout
            self.text_hidden_dropout = args.text_hidden_dropout
            self.encoder_text = nn.ModuleList([
                Intent_Encoder(self.text_dim, self.text_num_heads, self.text_dropout, self.text_hidden_dropout, 1)
                for _ in range(self.text_n_layers)
            ])

        if self.use_LLM:
            if self.LLM_dim != self.input_dim:
                self.LLM_proj = nn.Linear(self.LLM_dim, self.input_dim)
            self.LLM_n_layers = args.text_num_blocks
            self.LLM_num_heads = args.text_num_heads
            self.LLM_dropout = args.text_dropout
            self.LLM_hidden_dropout = args.text_hidden_dropout
            self.encoder_LLM = nn.ModuleList([
                Intent_Encoder(self.LLM_dim, self.LLM_num_heads, self.LLM_dropout, self.LLM_hidden_dropout, 1)
                for _ in range(self.LLM_n_layers)
            ])

        if self.use_text and self.use_LLM:
            self.text_LLM_gate = nn.Linear(self.input_dim * 2, self.input_dim)

        if self.use_image:
            if self.image_dim != self.input_dim:
                self.image_proj = nn.Linear(self.image_dim, self.input_dim)
            self.image_n_layers = args.image_num_blocks
            self.image_num_heads = args.image_num_heads
            self.image_dropout = args.image_dropout
            self.image_hidden_dropout = args.image_hidden_dropout
            self.encoder_image= nn.ModuleList([Intent_Encoder(self.image_dim, self.image_num_heads, self.image_dropout, self.image_hidden_dropout, 1) for _ in range(self.image_n_layers)])
        
        if self.use_price:
            self.price_n_layers = args.price_num_blocks
            self.price_num_heads = args.price_num_heads
            self.price_dropout = args.price_dropout
            self.price_hidden_dropout = args.price_hidden_dropout
            self.encoder_price= nn.ModuleList([Intent_Encoder(self.input_dim, self.price_num_heads, self.price_dropout, self.price_hidden_dropout, 1) for _ in range(self.price_n_layers)])
        
        if self.use_saleprice:
            self.saleprice_n_layers = args.saleprice_num_blocks
            self.saleprice_num_heads = args.saleprice_num_heads
            self.saleprice_dropout = args.saleprice_dropout
            self.saleprice_hidden_dropout = args.saleprice_hidden_dropout
            self.encoder_saleprice= nn.ModuleList([Intent_Encoder(self.input_dim, self.saleprice_num_heads, self.saleprice_dropout, self.saleprice_hidden_dropout, 1) for _ in range(self.saleprice_n_layers)])
        
        #position(+clozen)
        self.pos_emb = torch.nn.Embedding(self.max_len+1, self.input_dim, padding_idx=0)
        self.repeat_emb = torch.nn.Embedding(self.max_len+1, self.input_dim, padding_idx=0)
        
        ##########Fusion Encoder##########
        self.encoder_fusion = nn.ModuleList([Intent_Encoder(self.input_dim, self.heads, self.dropout, self.hidden_dropout, self.alpha) for _ in range(self.n_layers)])
        self.last_layernorm = torch.nn.LayerNorm(self.input_dim, eps=1e-8)
        self.cross_attn_fusion = nn.MultiheadAttention(embed_dim=self.input_dim, num_heads=self.fusion_num_heads, dropout=self.fusion_dropout, batch_first=True)
        ##########Linear Out or MLP out##########
        #Linear
        #token
        self.representation_linear = nn.Linear(self.input_dim, self.output_dim)

    def reverse_and_add_mean(self, feature_emb, mask, pad_id=0):
        reversed_x_1 = torch.zeros_like(feature_emb)
        for i in range(feature_emb.shape[0]):
            reversed_x_1[i] = feature_emb[i].flip(0)
        x_1 = reversed_x_1
        
        sum_x = (x_1 * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        mean_emb = (sum_x / lengths).unsqueeze(1)
        return torch.cat([mean_emb, x_1], dim=1)

    def forward(self, seqs, seqs_all):
        
        #########embedding module##########
        seqs_all = seqs_all.to(device)
        #Concat Features
        emb_size = 0

        reversed_seqs = torch.zeros_like(seqs)
        for i in range(seqs.shape[0]):
            reversed_seqs[i] = seqs[i].flip(0)
        seqs = reversed_seqs

        mask = (seqs != self.pad_id).unsqueeze(-1)

        mean_token_id = torch.ones_like(seqs[:, 0]).unsqueeze(1)
        seqs = torch.cat([mean_token_id, seqs], dim=1)
        seqs[:, 0] = self.num_items+100

        # Create key_padding_mask for the new seqs
        key_padding_mask = (seqs == self.pad_id)

        context_feats = []

        if self.use_image:
            image_emb = seqs_all[:,:,0:self.image_dim]
            image_emb = self.reverse_and_add_mean(image_emb, mask)
            emb_size += self.image_dim
            for transformer in self.encoder_image:
                image_emb, image_importance = transformer.forward(image_emb, key_padding_mask)
            image_feat =  image_emb * image_importance.to(torch.float)
            if self.image_dim != self.input_dim:
                image_feat = self.image_proj(image_feat)
            context_feats.append(self.image_scale * image_feat)

        if self.use_text:
            text_emb = seqs_all[:, :, emb_size:emb_size + self.text_dim]
            text_emb = self.reverse_and_add_mean(text_emb, mask)
            emb_size += self.text_dim
            for transformer in self.encoder_text:
                text_emb, text_importance = transformer(text_emb, key_padding_mask)
            text_feat = text_emb * text_importance.to(torch.float)
            if self.text_dim != self.input_dim:
                text_feat = self.text_proj(text_feat)
            text_feat = self.text_scale * text_feat

        if self.use_LLM:
            LLM_emb = seqs_all[:, :, emb_size:emb_size + self.LLM_dim]
            LLM_emb = self.reverse_and_add_mean(LLM_emb, mask)
            emb_size += self.LLM_dim
            for transformer in self.encoder_LLM:
                LLM_emb, LLM_importance = transformer(LLM_emb, key_padding_mask)
            LLM_feat = LLM_emb * LLM_importance.to(torch.float)
            if self.LLM_dim != self.input_dim:
                LLM_feat = self.LLM_proj(LLM_feat)
            LLM_feat = self.LLM_scale * LLM_feat

        # fusion
        if self.use_text and self.use_LLM:
            gate_input = torch.cat([text_feat, LLM_feat], dim=-1)   
            gate = torch.sigmoid(self.text_LLM_gate(gate_input))   
            fused_text_feat = gate * text_feat + (1.0 - gate) * LLM_feat
            context_feats.append(fused_text_feat)
        elif self.use_text:
            context_feats.append(text_feat)
        elif self.use_LLM:
            context_feats.append(LLM_feat)

        if self.use_price:
            if self.use_saleprice:
                price_emb = seqs_all[:,:,-2].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
            else:
                price_emb = seqs_all[:,:,-1].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
            price_emb = self.reverse_and_add_mean(price_emb, mask)
            for transformer in self.encoder_price:
                price_emb, price_importance = transformer.forward(price_emb, key_padding_mask)
            price_feat =  price_emb * price_importance.to(torch.float)
            context_feats.append(price_feat)
            
        if self.use_saleprice:
            saleprice_emb = seqs_all[:,:,-1].unsqueeze(-1).float().to(device).expand(-1, -1, self.input_dim)
            saleprice_emb = self.reverse_and_add_mean(saleprice_emb, mask)
            for transformer in self.encoder_saleprice:
                saleprice_emb, saleprice_importance = transformer.forward(saleprice_emb, key_padding_mask)
            saleprice_feat =  saleprice_emb * saleprice_importance.to(torch.float)
            context_feats.append(saleprice_feat)

        if self.use_token:
            token_emb = self.token(seqs.clone().detach().to(dtype=torch.long, device=device))
            for transformer in self.encoder_token:
                token_emb, token_importance = transformer.forward(token_emb, key_padding_mask)
            token_feat =  token_emb * token_importance.to(torch.float)

        x_1 = token_feat
        
        if context_feats:
            # Stack modalities: [B, L, M, D]
            context = torch.stack(context_feats, dim=2)

            B, L, M, D = context.shape

            # Reshape for per-item attention
            token_feat_flat = token_feat.view(B * L, 1, D)      # [B*L, 1, D]
            context_flat = context.view(B * L, M, D)            # [B*L, M, D]

            # Apply per-item cross-attention
            query_output, _ = self.cross_attn_fusion(
                query=token_feat_flat,  # [B*L, 1, D]
                key=context_flat,       # [B*L, M, D]
                value=context_flat      # [B*L, M, D]
            )  # Output: [B*L, 1, D]

            query_output = query_output.view(B, L, D)
            query_output = query_output * (~key_padding_mask).unsqueeze(-1)  # [B, L, D]

            # Residual connection
            x_1 = token_feat + query_output

        x_1 = self.representation_linear(x_1)  # [B, L+1, D]

        final_emb = x_1.to(torch.float)

        final_emb = F.normalize(final_emb, dim=2)
        #print(seqs[0, :])
        return seqs, final_emb
