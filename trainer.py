# +
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from utils import *

from tqdm import tqdm
import json
from pathlib import Path
import math
import pickle
import numpy as np

from torch.amp import autocast, GradScaler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -

# ## TransformerTrainer
# * def_calculate_loss
# * def_calculate_metrics
# * train
# * validation
# * test
# * create_optimizer

# +
class TransformerTrainer():
    def __init__(self, args, model, train_loader, val_loader, test_loader, Log_file):
        self.args = args
        
        self.use_token = args.use_token
        self.use_image = args.use_image
        self.use_text = args.use_text
        self.use_LLM = args.use_LLM
        self.use_price = args.use_price or args.use_price_pr
        self.use_saleprice = args.use_saleprice or args.use_saleprice_pr

        self.hm = self.args.dataset =="hm"
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if args.is_parallel:
            model = nn.DataParallel(model)
        model = model.to(device)  
        self.model = model  
        self.optimizer = self.create_optimizer()

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        self.model_code = args.model_code
        self.scheduler_code = args.scheduler_code
        if self.scheduler_code == "reducelr":
            self.lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 
                                                     mode='min',
                                                     factor=self.args.factor,
                                                     patience=self.args.patience)
        else:
            self.lr_scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size = args.decay_step, gamma=args.gamma)

        
        self.num_epochs = args.epoch
        self.metric_ks = args.metric_ks
        self.eval_idx = ['NDCG','HR','MRR','MAP','P','R','F1']
        self.batch_size = args.batch_size
        self.max_len = args.max_len
        self.y_pad_len = args.y_pad_len
        
        self.cosine_similarity = nn.CosineSimilarity(dim = -1, eps=1e-8)

        self.best_ndcg = -1.0
        
        self.Log_file = Log_file
        self.early_stop_step = args.early_stop_step

        self.scaler = GradScaler(enabled=False)
        
    def create_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)          
    
    def modelpreprocess(self, batch, negsamplesize):        
        #"X"/"Y"/"neg_list"/"x_image"/"y_image"/"neg_image"/"x_text"/"y_text"/"neg_text"/"x_price"/"x_saleprice"/"y_price"/"y_saleprice"/"neg_price"/"neg_saleprice"
        
        seqs_all_parts = []
        
        seqs = batch['X'].to(device)
        
            
        if self.use_image:
            seqs_image_embeddings = batch['x_image'].to(dtype=torch.float32, device=device)
            seqs_all_parts.append(seqs_image_embeddings)
           
        if self.use_text:
            seqs_text_embeddings= batch['x_text'].to(dtype=torch.float32, device=device)
            seqs_all_parts.append(seqs_text_embeddings)
        
        if self.use_LLM:
            seqs_LLM_embeddings= batch['x_LLM'].to(dtype=torch.float32, device=device)
            seqs_all_parts.append(seqs_LLM_embeddings)

        if self.use_price:
            seqs_price= batch['x_price'].to(dtype=torch.float32, device=device)
            seqs_all_parts.append(seqs_price.unsqueeze(2))
            
        if self.use_saleprice:
            seqs_saleprice= batch['x_saleprice'].to(dtype=torch.float32, device=device)
            seqs_all_parts.append(seqs_saleprice.unsqueeze(2))
        
            
        #image text price module 

        # 使用 torch.cat 拼接
        if len(seqs_all_parts) > 0:
            seqs_all = torch.cat(seqs_all_parts, dim=2).to(device)
        else:
            # 處理沒有任何部分的情況
            seqs_all = torch.zeros((self.batch_size, self.max_len, 0), device = device)

        return seqs, seqs_all

    #得到 candid items embeddings
    def get_gtneg_embedding(self, batch, mode):
        answers = batch['Y'].to(device)
        negs = batch['neg_list'].to(device)
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        # print(f"Answers: {answers[0]}")
        with torch.no_grad():
            if self.model_code == "sas" or self.model_code == "bert" or self.model_code == "bertplus" or self.model_code == "sasplus":
                ans_token_emb = model.token(answers.clone().detach().long().to(device))
                neg_token_emb = model.token(negs.clone().detach().long().to(device))
                gtneg = torch.cat([ans_token_emb,neg_token_emb], dim= 1)
                if self.model_code != "bertplus" and  self.model_code != "sasplus":
                    gtneg = model.representation_linear(gtneg)
                
            elif self.model_code == "mias":
                #Concat Features
                feature_list = []

                if self.use_token:
                    ans_token_emb = model.token(answers.clone().detach().long().to(device))
                    neg_token_emb = model.token(negs.clone().detach().long().to(device))
                    feature_list.append(torch.cat([ans_token_emb, neg_token_emb], dim=1))
                if self.use_image:
                    if self.args.image_dimension != self.args.input_dimension:
                        ans_image_emb = model.image_embedding_layer(batch['y_image'].type(torch.FloatTensor).to(device))
                        neg_image_emb = model.image_embedding_layer(batch['neg_image'].type(torch.FloatTensor).to(device))
                    else:
                        ans_image_emb = batch['y_image'].type(torch.FloatTensor).to(device)
                        neg_image_emb = batch['neg_image'].type(torch.FloatTensor).to(device)
                    feature_list.append(torch.cat([ans_image_emb, neg_image_emb], dim=1))
                if self.use_text:
                    if self.args.text_dimension != self.args.input_dimension:
                        ans_text_emb = model.text_embedding_layer(batch['y_text'].type(torch.FloatTensor).to(device))
                        neg_text_emb = model.text_embedding_layer(batch['neg_text'].type(torch.FloatTensor).to(device))
                    else:
                        ans_text_emb = batch['y_text'].type(torch.FloatTensor).to(device)
                        neg_text_emb = batch['neg_text'].type(torch.FloatTensor).to(device)
                    feature_list.append(torch.cat([ans_text_emb, neg_text_emb], dim=1))
                if self.use_LLM:
                    if self.args.LLM_dimension != self.args.input_dimension:
                        ans_LLM_emb = model.LLM_embedding_layer(batch['y_LLM'].type(torch.FloatTensor).to(device))
                        neg_LLM_emb = model.LLM_embedding_layer(batch['neg_LLM'].type(torch.FloatTensor).to(device))
                    else:
                        ans_LLM_emb = batch['y_LLM'].type(torch.FloatTensor).to(device)
                        neg_LLM_emb = batch['neg_LLM'].type(torch.FloatTensor).to(device)
                    feature_list.append(torch.cat([ans_LLM_emb, neg_LLM_emb], dim=1))
                if self.use_price:
                    ans_price_emb = batch['y_price'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    neg_price_emb = batch['neg_price'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    feature_list.append(torch.cat([ans_price_emb, neg_price_emb], dim=1))
                if self.use_saleprice:
                    ans_saleprice_emb = batch['y_saleprice'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    neg_saleprice_emb = batch['neg_saleprice'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    
                    feature_list.append(torch.cat([ans_saleprice_emb, neg_saleprice_emb], dim=1))                 
 
                gtneg = torch.cat(feature_list, dim=-1)
                gtneg = model.representation_linear(gtneg)
                    
            elif self.model_code == "mtst":
                y = {}
                modality_fusion = []
                if self.use_token:
                    modality_fusion.append('token')
                    ans_token_emb = model.token(answers.clone().detach().long().to(device))
                    neg_token_emb = model.token(negs.clone().detach().long().to(device))
                    y['token'] = torch.cat([ans_token_emb, neg_token_emb], dim=1)

                if self.use_image:
                    if self.args.image_dimension != self.args.input_dimension:
                        ans_image_emb = model.image_embedding_layer(batch['y_image'].type(torch.FloatTensor).to(device))
                        neg_image_emb = model.image_embedding_layer(batch['neg_image'].type(torch.FloatTensor).to(device))
                    else:
                        ans_image_emb = batch['y_image'].type(torch.FloatTensor).to(device)
                        neg_image_emb = batch['neg_image'].type(torch.FloatTensor).to(device)
                    y['image'] = torch.cat([ans_image_emb, neg_image_emb], dim=1)
                    modality_fusion.append('image')

                if self.use_text:
                    if self.args.text_dimension != self.args.input_dimension:
                        ans_text_emb = model.text_embedding_layer(batch['y_text'].type(torch.FloatTensor).to(device))
                        neg_text_emb = model.text_embedding_layer(batch['neg_text'].type(torch.FloatTensor).to(device))
                    else:
                        ans_text_emb = batch['y_text'].type(torch.FloatTensor).to(device)
                        neg_text_emb = batch['neg_text'].type(torch.FloatTensor).to(device)
                    
                    y['text'] = torch.cat([ans_text_emb, neg_text_emb], dim=1)
                    modality_fusion.append('text')
                                
                if self.use_price:
                    ans_price_emb = batch['y_price'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    neg_price_emb = batch['neg_price'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    y['price'] = torch.cat([ans_price_emb, neg_price_emb], dim=1)
                    modality_fusion.append('price')
                if self.use_saleprice:
                    ans_saleprice_emb = batch['y_saleprice'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    neg_saleprice_emb = batch['neg_saleprice'].type(torch.FloatTensor).to(device).unsqueeze(2).expand(-1, -1, model.input_dim)
                    y['saleprice'] = torch.cat([ans_saleprice_emb, neg_saleprice_emb], dim=1)
                    modality_fusion.append('saleprice')
                
                
                for modality in modality_fusion:
                    if modality == "token":
                        y[modality] = model.representation_linear_token(y[modality])
                    elif modality == "image":
                        y[modality] = model.representation_linear_image(y[modality])
                    elif modality == "text":
                        y[modality] = model.representation_linear_text(y[modality])
                    # elif modality == "prompt":
                    #     y[modality] = model.representation_linear_prompt(y[modality])
                    elif modality == "price":
                        y[modality] = model.representation_linear_price(y[modality])
                    elif modality == "saleprice":
                        y[modality] = model.representation_linear_saleprice(y[modality])
                gtneg = torch.cat([y[mod] for mod in modality_fusion], dim=2) 
            
            elif self.model_code == "ours":
                co_attention = model.cross_attn_fusion
                D = model.input_dim

                def fuse_modalities(token_ids, image, text, llm, price, saleprice, proj_image, proj_text, proj_llm, mask):
                    B, K = token_ids.shape
                    D = model.input_dim
                    device = token_ids.device

                    # token embedding
                    token_emb = model.token(token_ids.view(-1)).view(B*K, 1, D)  # [B*K, 1, D]

                    context_list, mask_list = [], []

                    if self.use_image:
                        img = image.float().to(device).view(B*K, -1)
                        if self.args.image_dimension != D:
                            img = proj_image(img)
                        img = img.view(B*K, 1, D)
                        img = img * model.image_scale
                        context_list.append(img)
                        mask_list.append((img.abs().sum(dim=-1) == 0))  # [B*K, 1]

                    if self.use_text:
                        txt = text.float().to(device).view(B*K, -1)
                        if self.args.text_dimension != D:
                            txt = proj_text(txt)
                        txt = txt.view(B*K, 1, D)
                        txt = model.text_scale * txt
                        txt_mask = (txt.abs().sum(dim=-1) == 0)

                    if self.use_LLM:
                        llm_x = llm.float().to(device).view(B*K, -1)
                        if self.args.LLM_dimension != D:
                            llm_x = proj_llm(llm_x)
                        llm = llm_x.view(B*K, 1, D)
                        llm = model.LLM_scale * llm
                        llm_mask = (llm.abs().sum(dim=-1) == 0)

                    if self.use_text and self.use_LLM:
                        gate_input = torch.cat([txt, llm], dim=-1)
                        gate = torch.sigmoid(model.text_LLM_gate(gate_input))
                        fused_txt = gate * txt + (1 - gate) * llm

                        fused_mask = torch.logical_and(txt_mask, llm_mask)

                        context_list.append(fused_txt)
                        mask_list.append(fused_mask)

                    elif self.use_text:
                        context_list.append(txt)
                        mask_list.append(txt_mask)

                    elif self.use_LLM:
                        context_list.append(llm)
                        mask_list.append(llm_mask)

                    if self.use_price:
                        prc = price.float().to(device).view(B*K, 1, 1).expand(-1, 1, D)
                        context_list.append(prc)
                        mask_list.append(torch.zeros(B*K, 1, dtype=torch.bool, device=device))

                    if self.use_saleprice:
                        sprc = saleprice.float().to(device).view(B*K, 1, 1).expand(-1, 1, D)
                        context_list.append(sprc)
                        mask_list.append(torch.zeros(B*K, 1, dtype=torch.bool, device=device))

                    if context_list:
                        context = torch.cat(context_list, dim=1)                         # [B*K, M, D]
                        key_padding_mask = torch.cat(mask_list, dim=1).to(device)        # [B*K, M] (bool later)

                        # If token is padding, mask all its modalities
                        if mask is not None:
                            token_mask = (~mask.view(B*K)).unsqueeze(1).expand(-1, context.size(1))
                            key_padding_mask = torch.logical_or(key_padding_mask, token_mask)

                        key_padding_mask = key_padding_mask.bool()

                        # Detect rows where ALL keys are masked
                        all_masked = key_padding_mask.all(dim=1)                         # [B*K]
                        fused = token_emb.clone()

                        # Run attention only on rows that have any unmasked keys
                        if (~all_masked).any():
                            q = token_emb[~all_masked]            # [n_ok, 1, D]
                            ctx = context[~all_masked]            # [n_ok, M, D]
                            kpm = key_padding_mask[~all_masked]   # [n_ok, M]

                            # co_attention must be batch_first=True
                            q_out, _ = co_attention(q, ctx, ctx, key_padding_mask=kpm)   # [n_ok, 1, D]
                            fused[~all_masked] = q + q_out

                    else:
                        fused = token_emb

                    # Sanitize any residual NaN/Inf
                    fused = torch.nan_to_num(fused, nan=0.0, neginf=0.0, posinf=0.0)

                    return fused.view(B, K, D)

                # === Masks ===
                ans_mask = (answers != 0)  # mask out padding
                neg_mask = (negs != 0)

                # === Fuse ===
                ans_fused = fuse_modalities(
                    token_ids=answers,
                    image=batch['y_image'] if self.use_image else None,
                    text=batch['y_text'] if self.use_text else None,
                    llm=batch['y_LLM'] if self.use_LLM else None,
                    price=batch['y_price'] if self.use_price else None,
                    saleprice=batch['y_saleprice'] if self.use_saleprice else None,
                    proj_image=model.image_proj if self.use_image else None,
                    proj_text=model.text_proj if self.use_text else None,
                    proj_llm=model.LLM_proj if self.use_LLM else None,
                    mask=ans_mask
                )

                neg_fused = fuse_modalities(
                    token_ids=negs,
                    image=batch['neg_image'] if self.use_image else None,
                    text=batch['neg_text'] if self.use_text else None,
                    llm=batch['neg_LLM'] if self.use_LLM else None,
                    price=batch['neg_price'] if self.use_price else None,
                    saleprice=batch['neg_saleprice'] if self.use_saleprice else None,
                    proj_image=model.image_proj if self.use_image else None,
                    proj_text=model.text_proj if self.use_text else None,
                    proj_llm=model.LLM_proj if self.use_LLM else None,
                    mask=neg_mask
                )

                # === Final Representation ===
                ans_fused = model.representation_linear(ans_fused)  # [B, K1, D]
                neg_fused = model.representation_linear(neg_fused)

                ans_fused = torch.where(ans_mask.unsqueeze(-1), ans_fused, torch.zeros_like(ans_fused))
                neg_fused = torch.where(neg_mask.unsqueeze(-1), neg_fused, torch.zeros_like(neg_fused))

                # Final concat
                gtneg = torch.cat([ans_fused, neg_fused], dim=1) # [B, K1+K2, D]

                if self.hm:
                    cand_bro_pop = None
                else:
                    y_bro_pop = batch['y_browsed_pop'].to(device).float()      # [B, K1]
                    neg_bro_pop = batch['neg_browsed_pop'].to(device).float() 
                    cand_bro_pop = torch.cat([y_bro_pop, neg_bro_pop], dim=1) 
                
                y_pur_pop = batch['y_purchased_pop'].to(device).float()      # [B, K1]
                neg_pur_pop = batch['neg_purchased_pop'].to(device).float() 
                cand_pur_pop = torch.cat([y_pur_pop, neg_pur_pop], dim=1) 
                
                return gtneg, answers, negs, cand_bro_pop, cand_pur_pop

        return gtneg, answers, negs
                


    def calculate_loss(self, batch):
        
        seqs, seqs_all= self.modelpreprocess(batch,self.args.train_negative_sample_size) 
        
        #torch.Size([64, 1, 512]),torch.Size([64, 150, 512])
        logits= self.model(seqs, seqs_all, True)

        #get groundtruth and neg sampling embeddings
        gtneg, answers, negs= self.get_gtneg_embedding(batch, "train")


        # 擴展預測向量和所有正副樣本比較
        logits_expanded = logits.expand(-1, gtneg.size(1), -1)  # [64, 150, 512]

        # 計算cosine_similarity
        cos_sim = self.cosine_similarity(logits_expanded, gtneg)  # [64, 150]



        poss_cos_sim = torch.sigmoid(cos_sim[:, :self.y_pad_len])
        neg_cos_sim = torch.sigmoid(cos_sim[:, self.y_pad_len:])

        loss_poss_all = torch.log(poss_cos_sim)
        loss_neg_all = torch.log(1.0 - neg_cos_sim).sum(dim=1)


        ####BCE LOSS###
        total_loss = 0.0

        for i in range(len(seqs)):

            anslength = (answers[i] != 0).sum().item()

            loss_poss_seq = loss_poss_all[i][self.y_pad_len - anslength:]


            loss_neg = loss_neg_all[i]


            loss_poss = (torch.zeros(1)).to(device)

            for l in range(0, anslength):
                loss_poss += loss_poss_seq[l]

            loss_poss = torch.div(loss_poss, anslength)*self.args.train_negative_sample_size

            bce_loss = -1* (loss_poss+loss_neg)/(anslength + self.args.train_negative_sample_size)

            total_loss += bce_loss


        return total_loss/len(seqs)
        

    
    
    def calculate_metrics(self, batch, mode = "val"):
        
        seqs, seqs_all = self.modelpreprocess(batch, self.args.test_negative_sample_size)

        #torch.Size([64, 1, 512]),torch.Size([64, 150, 512])
        logits = self.model(seqs, seqs_all, False)
        #print(logits[1])


        #get groundtruth and neg sampling embeddings
        gtneg, answers, negs = self.get_gtneg_embedding(batch, "eval")  


        # 擴展預測向量和所有正副樣本比較
        logits_expanded = logits.expand(-1, gtneg.size(1), -1)  # [64, 150, 512]

        # 計算cosine_similarity
        cos_sim = self.cosine_similarity(logits_expanded, gtneg)  # [64, 150]

        # answers: [B, y_pad_len], negs: [B, neg_pad_len]
        answers_mask = (answers != 0).float()  
        negs_mask = torch.ones_like(negs, dtype=torch.float32) 

        gtneg_mask = torch.cat([answers_mask, negs_mask], dim=1)

        cos_sim = cos_sim.masked_fill(gtneg_mask == 0, float('-inf'))

        # Get top-k predictions
        topk_values, topk_indices = torch.topk(cos_sim, max(self.metric_ks)+self.y_pad_len, dim = -1, largest=True, sorted=True)

        #real label
        gtneg_idx = torch.concat((answers, negs), 1)  # [64, 150]

        predictions_batch = torch.gather(gtneg_idx, 1, topk_indices).tolist()

        final_preds = []
        for pred_list in predictions_batch:
            filtered = [item for item in pred_list if item != 0]
            final_preds.append(filtered)

        metrics = count_batch_metrics(self.metric_ks, len(seqs), final_preds, answers)

        return metrics
    
    
    def calculate_metrics_loss(self, batch):
        
        seqs, seqs_all = self.modelpreprocess(batch, self.args.test_negative_sample_size)
        
        logits = self.model(seqs, seqs_all, False)

        #get groundtruth and neg sampling embeddings
        gtneg, answers, negs = self.get_gtneg_embedding(batch, "eval")  
        
        gtneg = torch.nan_to_num(gtneg, nan=0.0, neginf=0.0, posinf=0.0)
        gtneg = F.normalize(gtneg, dim=-1, eps=1e-8)

        output = torch.nan_to_num(output, nan=0.0, neginf=0.0, posinf=0.0)
        output = F.normalize(output, dim=-1, eps=1e-8)

        # 擴展預測向量和所有正副樣本比較
        logits_expanded = logits.expand(-1, gtneg.size(1), -1)

        # 計算cosine_similarity
        cos_sim = self.cosine_similarity(logits_expanded, gtneg)
        
        ####BCE LOSS###
        total_loss = 0.0        
        poss_cos_sim = torch.sigmoid(cos_sim[:, :self.y_pad_len])
        neg_cos_sim = torch.sigmoid(cos_sim[:, self.y_pad_len:])
        
        loss_poss_all = torch.log(poss_cos_sim)
        loss_neg_all = torch.log(1.0 - neg_cos_sim).sum(dim=1)
        
        for i in range(len(seqs)):
            
            anslength = (answers[i] != 0).sum().item()
            
            loss_poss_seq = loss_poss_all[i][self.y_pad_len - anslength:]
            
            loss_neg = loss_neg_all[i]
            
            loss_poss = (torch.zeros(1)).to(device)
            
            for l in range(0, anslength):
                loss_poss += loss_poss_seq[l]
                
            loss_poss = torch.div(loss_poss, anslength)*self.args.test_negative_sample_size
            
            bce_loss = -1* (loss_poss+loss_neg)/(anslength + self.args.test_negative_sample_size)
              
            total_loss += bce_loss
        
        
        
        
        ####Metrics###
        
        # answers: [B, y_pad_len], negs: [B, neg_pad_len]
        answers_mask = (answers != 0).float()  
        negs_mask = torch.ones_like(negs, dtype=torch.float32) 

        gtneg_mask = torch.cat([answers_mask, negs_mask], dim=1)

        cos_sim = cos_sim.masked_fill(gtneg_mask == 0, float('-inf'))
        
        
        # Get top-k predictions
        topk_values, topk_indices = torch.topk(cos_sim, max(self.metric_ks)+self.y_pad_len, dim = -1, largest=True, sorted=True)

        #real label
        gtneg_idx = torch.concat((answers, negs), 1)  # [64, 150]

        predictions_batch = torch.gather(gtneg_idx, 1, topk_indices).tolist()

        final_preds = []
        for pred_list in predictions_batch:
            filtered = [item for item in pred_list if item != 0]
            final_preds.append(filtered)

        metrics = count_batch_metrics(self.metric_ks, len(seqs), final_preds, answers)

        return metrics, total_loss/len(seqs)


    ####
    # loss and metrics calculating for MiaSRec

    def calculate_loss_mias(self, batch):

        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

        seqs, seqs_all = self.modelpreprocess(batch,self.args.train_negative_sample_size) 
        item_seq, output= model(seqs, seqs_all)
        #print("Sample item_seq[0]:", item_seq[0].tolist())

        cand_bro_pop = None
        cand_pur_pop = None
        
        #get groundtruth and neg sampling embeddings
        if self.model_code =='ours':
            beta_logit = torch.sigmoid(model.beta_raw)
            gtneg, answers, negs, cand_bro_pop, cand_pur_pop,= self.get_gtneg_embedding(batch, "train")
        else:
            beta_logit = self.args.beta_logit
            gtneg, answers, negs = self.get_gtneg_embedding(batch, "train")

        gtneg = torch.nan_to_num(gtneg, nan=0.0, neginf=0.0, posinf=0.0)
        gtneg = F.normalize(gtneg, dim=-1, eps=1e-8)

        output = torch.nan_to_num(output, nan=0.0, neginf=0.0, posinf=0.0)
        output = F.normalize(output, dim=-1, eps=1e-8)

        # output: [B, L+1, D]
        # gtneg:  [B, P+N, D]

        # Cosine similarity between each token and gtneg
        sim_all = torch.einsum("bld,bnd->bln", output, gtneg)  # [B, L+1, P+N]

        mask = (item_seq != 0).unsqueeze(-1)  # [B, L+1, 1]
        sim_all_masked = sim_all.masked_fill(mask == 0, float('-inf'))

        # Max and mean scores
        max_scores = torch.max(sim_all_masked, dim=1)[0]  # [B, P+N]
        mean_scores = (sim_all * mask.float()).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        # print(f"Max Score: {max_scores[0]}")
        # print(f"Mean Score: {mean_scores[0]}")
        # Weighted score
        cos_sim = beta_logit * max_scores + (1 - beta_logit) * mean_scores
        #print(f"Final Score: {cos_sim[0]}")

        # Popularity prior with length-adaptive gamma
        if self.model_code =='ours':
            L = mask.squeeze(-1).sum(dim=1).float()

            if cand_bro_pop is not None:
                gamma_bro = torch.sigmoid(model.gamma_bro_raw + model.pop_len_w * (3.0 - L))
                gamma_bro = gamma_bro.unsqueeze(-1)

                cos_sim = cos_sim + gamma_bro * cand_bro_pop

            gamma_pur = torch.sigmoid(model.gamma_pur_raw + model.pop_len_w * (3.0 - L))
            gamma_pur = gamma_pur.unsqueeze(-1)

            cos_sim = cos_sim + gamma_pur * cand_pur_pop
            
        #### BCE LOSS ###
        poss_cos_sim = torch.sigmoid(cos_sim[:, :self.y_pad_len])
        neg_cos_sim = torch.sigmoid(cos_sim[:, self.y_pad_len:])

        loss_poss_all = torch.log(poss_cos_sim) 
        loss_neg_all = torch.log(1.0 - neg_cos_sim).sum(dim=1)


        ####BCE LOSS###
        total_loss = 0.0

        for i in range(len(seqs)):
            
            anslength = (answers[i] != 0).sum().item()

            loss_poss_seq = loss_poss_all[i][self.y_pad_len - anslength:]


            loss_neg = loss_neg_all[i]


            loss_poss = (torch.zeros(1)).to(device)

            for l in range(0, anslength):
                loss_poss += loss_poss_seq[l]

            loss_poss = torch.div(loss_poss, anslength)*self.args.train_negative_sample_size

            bce_loss = -1* (loss_poss+loss_neg)/(anslength + self.args.train_negative_sample_size)

            total_loss += bce_loss


        return total_loss/len(seqs)
        

    
    
    def calculate_metrics_mias(self, batch, mode = "val"):
        
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        
        seqs, seqs_all = self.modelpreprocess(batch,self.args.train_negative_sample_size) 
        item_seq, output= model(seqs, seqs_all)

        cand_bro_pop = None
        cand_pur_pop = None

        #get groundtruth and neg sampling embeddings
        if self.model_code =='ours':
            beta_logit = torch.sigmoid(model.beta_raw)
            gtneg, answers, negs, cand_bro_pop, cand_pur_pop,= self.get_gtneg_embedding(batch, "train")
        else:
            beta_logit = self.args.beta_logit
            gtneg, answers, negs = self.get_gtneg_embedding(batch, "train")

        gtneg = torch.nan_to_num(gtneg, nan=0.0, neginf=0.0, posinf=0.0)
        gtneg = F.normalize(gtneg, dim=-1, eps=1e-8)

        output = torch.nan_to_num(output, nan=0.0, neginf=0.0, posinf=0.0)
        output = F.normalize(output, dim=-1, eps=1e-8)

        # output: [B, L+1, D]
        # gtneg:  [B, P+N, D]

        # Cosine similarity between each token and gtneg
        sim_all = torch.einsum("bld,bnd->bln", output, gtneg)  # [B, L+1, P+N]

        mask = (item_seq != 0).unsqueeze(-1)  # [B, L+1, 1]
        sim_all_masked = sim_all.masked_fill(mask == 0, float('-inf'))

        # Max and mean scores
        max_scores = torch.max(sim_all_masked, dim=1)[0]  # [B, P+N]
        mean_scores = (sim_all * mask.float()).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        # print(f"Max Score: {max_scores[0]}")
        # print(f"Mean Score: {mean_scores[0]}")
        # Weighted score
        cos_sim = beta_logit * max_scores + (1 - beta_logit) * mean_scores
        #print(f"Final Score: {cos_sim[0]}")

        # Popularity prior with length-adaptive gamma
        if self.model_code =='ours':
            L = mask.squeeze(-1).sum(dim=1).float()

            if cand_bro_pop is not None:
                gamma_bro = torch.sigmoid(model.gamma_bro_raw + model.pop_len_w * (3.0 - L))
                gamma_bro = gamma_bro.unsqueeze(-1)

                cos_sim = cos_sim + gamma_bro * cand_bro_pop

            gamma_pur = torch.sigmoid(model.gamma_pur_raw + model.pop_len_w * (3.0 - L))
            gamma_pur = gamma_pur.unsqueeze(-1)

            cos_sim = cos_sim + gamma_pur * cand_pur_pop


        # Get top-k predictions
        topk_values, topk_indices = torch.topk(cos_sim, max(self.metric_ks)+self.y_pad_len, dim = -1, largest=True, sorted=True)

        #real label
        gtneg_idx = torch.concat((answers, negs), 1) 
        #print(f"Sample gtneg_idx: {gtneg_idx[0]}")

        predictions_batch = torch.gather(gtneg_idx, 1, topk_indices).tolist()

        final_preds = []
        for pred_list in predictions_batch:
            filtered = [item for item in pred_list if item != 0]
            final_preds.append(filtered)

        #print(f"Sample prediction: {final_preds[0]}")
        metrics = count_batch_metrics(self.metric_ks, len(seqs), final_preds, answers)
       #print(metrics)
        return metrics
    
    
    def calculate_metrics_loss_mias(self, batch):
        
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        
        seqs, seqs_all = self.modelpreprocess(batch,self.args.train_negative_sample_size) 
        item_seq, output= model(seqs, seqs_all)
        
        # remove mean token
        output = output[:, 1:, :]         
        item_seq = item_seq[:, 1:] 

        cand_bro_pop = None
        cand_pur_pop = None

        #get groundtruth and neg sampling embeddings
        if self.model_code =='ours':
            beta_logit = torch.sigmoid(model.beta_raw)
            gtneg, answers, negs, cand_bro_pop, cand_pur_pop= self.get_gtneg_embedding(batch, "train")
        else:
            beta_logit = self.args.beta_logit
            gtneg, answers, negs = self.get_gtneg_embedding(batch, "train")
        
        #get groundtruth and neg sampling embeddings
        gtneg, answers, negs= self.get_gtneg_embedding(batch, "train")

        gtneg = torch.nan_to_num(gtneg, nan=0.0, neginf=0.0, posinf=0.0)
        gtneg = F.normalize(gtneg, dim=-1, eps=1e-8)

        output = torch.nan_to_num(output, nan=0.0, neginf=0.0, posinf=0.0)
        output = F.normalize(output, dim=-1, eps=1e-8)

        # output: [B, L+1, D]
        # gtneg:  [B, P+N, D]

        # Cosine similarity between each token and gtneg
        sim_all = torch.einsum("bld,bnd->bln", output, gtneg)  # [B, L+1, P+N]

        mask = (item_seq != 0).unsqueeze(-1)  # [B, L+1, 1]
        sim_all_masked = sim_all.masked_fill(mask == 0, float('-inf'))

        # Max and mean scores
        max_scores = torch.max(sim_all_masked, dim=1)[0]  # [B, P+N]
        mean_scores = (sim_all * mask.float()).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        # print(f"Max Score: {max_scores[0]}")
        # print(f"Mean Score: {mean_scores[0]}")
        # Weighted score
        cos_sim = beta_logit * max_scores + (1 - beta_logit) * mean_scores
        #print(f"Final Score: {cos_sim[0]}")

        # Popularity prior with length-adaptive gamma
        if self.model_code =='ours':
            L = mask.squeeze(-1).sum(dim=1).float()

            if cand_bro_pop is not None:
                gamma_bro = torch.sigmoid(model.gamma_bro_raw + model.pop_len_w * (3.0 - L))
                gamma_bro = gamma_bro.unsqueeze(-1)

                cos_sim = cos_sim + gamma_bro * cand_bro_pop

            gamma_pur = torch.sigmoid(model.gamma_pur_raw + model.pop_len_w * (3.0 - L))
            gamma_pur = gamma_pur.unsqueeze(-1)

            cos_sim = cos_sim + gamma_pur * cand_pur_pop


        ####BCE LOSS###
        total_loss = 0.0        
        poss_cos_sim = torch.sigmoid(cos_sim[:, :self.y_pad_len])
        neg_cos_sim = torch.sigmoid(cos_sim[:, self.y_pad_len:])
        
        loss_poss_all = torch.log(poss_cos_sim)
        loss_neg_all = torch.log(1.0 - neg_cos_sim).sum(dim=1)
        
        for i in range(len(seqs)):
            
            anslength = (answers[i] != 0).sum().item()
            
            loss_poss_seq = loss_poss_all[i][self.y_pad_len - anslength:]
            
            loss_neg = loss_neg_all[i]
            
            loss_poss = (torch.zeros(1)).to(device)
            
            for l in range(0, anslength):
                loss_poss += loss_poss_seq[l]
                
            loss_poss = torch.div(loss_poss, anslength)*self.args.test_negative_sample_size
            
            bce_loss = -1* (loss_poss+loss_neg)/(anslength + self.args.test_negative_sample_size)
              
            total_loss += bce_loss
        
        
        
        
        ####Metrics###
        
        # answers: [B, y_pad_len], negs: [B, neg_pad_len]
        answers_mask = (answers != 0).float()  
        negs_mask = torch.ones_like(negs, dtype=torch.float32) 

        gtneg_mask = torch.cat([answers_mask, negs_mask], dim=1)

        cos_sim = cos_sim.masked_fill(gtneg_mask == 0, float('-inf'))
        
        
        # Get top-k predictions
        topk_values, topk_indices = torch.topk(cos_sim, max(self.metric_ks)+self.y_pad_len, dim = -1, largest=True, sorted=True)

        #real label
        gtneg_idx = torch.concat((answers, negs), 1)  # [64, 150]
        print(f"Sample gtneg: {gtneg_idx[0]}")

        predictions_batch = torch.gather(gtneg_idx, 1, topk_indices).tolist()

        final_preds = []
        for pred_list in predictions_batch:
            filtered = [item for item in pred_list if item != 0]
            # if len(final_preds) <3:
            #     print(filtered)
            #     print(answers[len(final_preds)])
            #     print(negs[len(final_preds)])
            final_preds.append(filtered)

        print(f"Sample prediction: {final_preds[0]}")
        metrics = count_batch_metrics(self.metric_ks, len(seqs), final_preds, answers)
        #print(metrics)
        return metrics, total_loss/len(seqs)
    
    def train(self):
        self.validate(0)  # Initial validation before training starts

        ### Prepare Early Stop ###
        early_stop = 0
        current_ndcg = self.best_ndcg

        for epoch in range(self.num_epochs):
            self.model.train()

            iterator = self.train_loader
            total_loss = 0.0
            accum_iter = 0

            for batch_idx, batch in tqdm(enumerate(self.train_loader)):
                self.optimizer.zero_grad(set_to_none=True)

                # Forward under autocast (mixed precision if enabled)
                with autocast(device_type='cuda', enabled=self.scaler.is_enabled()):
                    if self.model_code in ['mias', 'ours']:
                        loss = self.calculate_loss_mias(batch)
                    else:
                        loss = self.calculate_loss(batch)

                if not torch.isfinite(loss):
                    print(f"Non-finite loss at epoch {epoch}, batch {batch_idx}. Skipping step.")
                    continue

                self.scaler.scale(loss).backward()

                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Log loss
                bs = batch['X'].size(0)
                total_loss += loss.item() * bs
                accum_iter += bs

            self.Log_file.info('Epoch {} : Training -> Total Loss: {}'.format(epoch, total_loss/accum_iter))

            if self.scheduler_code == "reducelr":
                val_loss = self.validate2(epoch)
                self.lr_scheduler.step(val_loss) 
            else:
                self.validate(epoch)
                self.lr_scheduler.step()

            # Logging current learning rate
            current_lr = self.lr_scheduler.optimizer.param_groups[0]['lr']
            self.Log_file.info(f"Epoch {epoch}, Current learning rate: {current_lr}")

            # Early stopping
            if self.best_ndcg == current_ndcg:
                early_stop += 1
            else:
                early_stop = 0
            current_ndcg = self.best_ndcg

            if early_stop == self.early_stop_step:
                self.Log_file.info('No Improving, Early Stop!')
                self.Log_file.info(f'Current Epoch : {epoch}, Current Best NDCG@5 {self.best_ndcg}')
                break          
        


    def validate(self, epoch):
        self.model.eval()
        
        metrics = {}
        for k in sorted(self.metric_ks, reverse=True):
            for name in self.eval_idx:
                metrics[f'{name}@{k}'] = 0.0

        accum_iter = 0

        with torch.no_grad():
            iterator = self.val_loader
            for batch_idx, batch in enumerate(iterator):
                if self.model_code == 'mias' or self.model_code == 'ours':
                    metrics_batch = self.calculate_metrics_mias(batch, mode = "val")
                else:
                    metrics_batch = self.calculate_metrics(batch, mode = "val")
                # if self.args.text_embedding_len!=1:
                #     textgate_weights_list.append(self.model.gates_text.detach().cpu())
                
                for k in sorted(self.metric_ks, reverse=True):
                    for name in self.eval_idx:
                        metrics[f'{name}@{k}'] += metrics_batch[f'{name}@{k}'] * batch['X'].size(0)
                accum_iter += batch['X'].size(0)
            #self.model.module.state_dict() if self.args['is_parallel'] else
            #Saving the recent model
#             model_checkpoint = self.args.model_checkpoint_dir
#             model_state_dict = {'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict()}
#             torch.save(model_state_dict, os.path.join(model_checkpoint, self.args.dataset, self.args.recent_modelname))
            
            for k in sorted(self.metric_ks, reverse=True):
                for name in self.eval_idx:
                    metrics[f'{name}@{k}'] = metrics[f'{name}@{k}'] / accum_iter

            #Saving the best model
            if metrics['NDCG@%d' % 5] > self.best_ndcg:
                self.Log_file.info('<Saving the Best Model!>...Epoch {}'.format(epoch))
                self.best_ndcg = metrics['NDCG@%d' % 5]

                model_checkpoint = os.path.join(self.args.model_checkpoint_dir, self.args.dataset)
                if not os.path.isdir(model_checkpoint):
                    os.makedirs(model_checkpoint, exist_ok=True)
                model_state_dict = {
                    'model_state_dict': (
                        self.model.module.state_dict()
                        if isinstance(self.model, torch.nn.DataParallel)
                        else self.model.state_dict()
                    ),
                    'optimizer_state_dict': self.optimizer.state_dict()
                }

                save_path = os.path.join(model_checkpoint, self.args.best_modelname)
                try:
                    torch.save(model_state_dict, save_path)
                    self.Log_file.info(f"Best model saved at: {save_path}")
                except Exception as e:
                    self.Log_file.error(f"Error saving model at {save_path}: {e}")
                    raise e        
        
        Metrics_LOG("Validation", epoch, metrics, self.metric_ks, self.eval_idx, self.Log_file)

    def validate2(self, epoch):
        self.model.eval()
        
        metrics = {}
        for k in sorted(self.metric_ks, reverse=True):
            for name in self.eval_idx:
                metrics[f'{name}@{k}'] = 0.0
        total_loss = 0.0
        accum_iter = 0
        

        with torch.no_grad():
            iterator = self.val_loader
            for batch_idx, batch in enumerate(iterator):
                if self.model_code == 'mias' or self.model_code == 'ours':
                    metrics_batch, loss = self.calculate_metrics_loss_mias(batch)
                else:
                    metrics_batch, loss = self.calculate_metrics_loss(batch)
                total_loss += loss.item()* batch['X'].size(0)
                for k in sorted(self.metric_ks, reverse=True):
                    for name in self.eval_idx:

                        metrics[f'{name}@{k}'] += metrics_batch[f'{name}@{k}'] * batch['X'].size(0)
                accum_iter += batch['X'].size(0)
            val_loss =  total_loss/accum_iter
            self.Log_file.info('Epoch {} : Validation -> Total Loss: {}'.format(epoch, val_loss))
            #self.model.module.state_dict() if self.args['is_parallel'] else
            #Saving the recent model
            model_checkpoint = self.args.model_checkpoint_dir
            model_state_dict = {
                'model_state_dict': (
                    self.model.module.state_dict()
                    if isinstance(self.model, torch.nn.DataParallel)
                    else self.model.state_dict()
                ),
                'optimizer_state_dict': self.optimizer.state_dict()
            }
            torch.save(model_state_dict, os.path.join(model_checkpoint, self.args.dataset, self.args.recent_modelname))
                        
            for k in sorted(self.metric_ks, reverse=True):
                for name in self.eval_idx:
                    metrics[f'{name}@{k}'] = metrics[f'{name}@{k}'] / accum_iter

            #Saving the best model
            if metrics['NDCG@%d' % 5] > self.best_ndcg:
                self.Log_file.info('<Saving the Best Model!>...Epoch {}'.format(epoch))
                self.best_ndcg = metrics['NDCG@%d' % 5]

                model_checkpoint = self.args.model_checkpoint_dir
                model_state_dict = {
                    'model_state_dict': (
                        self.model.module.state_dict()
                        if isinstance(self.model, torch.nn.DataParallel)
                        else self.model.state_dict()
                    ),
                    'optimizer_state_dict': self.optimizer.state_dict()
                }
                torch.save(model_state_dict, os.path.join(model_checkpoint, self.args.dataset, self.args.best_modelname))                 
            
                if isinstance(self.model, torch.nn.DataParallel):
                    norm_weights = self.model.module.normalized_weights
                else:
                    norm_weights = self.model.normalized_weights

                self.Log_file.info(f"Normalized Weights: {norm_weights}")
        
        Metrics_LOG("Validation", epoch, metrics, self.metric_ks, self.eval_idx, self.Log_file)
        return val_loss
    
    def test(self):
        self.Log_file.info('Testing best model with the test set!')
        best_model = torch.load(os.path.join(self.args.model_checkpoint_dir, self.args.dataset, self.args.best_modelname)).get('model_state_dict')
        
        if isinstance(self.model, torch.nn.DataParallel):
            self.model.module.load_state_dict(best_model)
        else:
            self.model.load_state_dict(best_model)

        self.model.eval()
        metrics = {}
        for k in sorted(self.metric_ks, reverse=True):
            for name in self.eval_idx:
                metrics[f'{name}@{k}'] = 0.0

        accum_iter = 0
                    

        with torch.no_grad():
            iterator = self.test_loader

            for batch_idx, batch in enumerate(iterator):
                if self.model_code == 'mias' or self.model_code == 'ours':
                    metrics_batch= self.calculate_metrics_mias(batch, mode = "test")
                else:
                    metrics_batch= self.calculate_metrics(batch, mode = "test")
                for k in sorted(self.metric_ks, reverse=True):
                    for name in self.eval_idx:
                        metrics[f'{name}@{k}'] += metrics_batch[f'{name}@{k}'] * batch['X'].size(0)

                accum_iter += batch['X'].size(0)
                
                
            for k in sorted(self.metric_ks, reverse=True):
                for name in self.eval_idx:
                        metrics[f'{name}@{k}'] = metrics[f'{name}@{k}'] / accum_iter

        

            Metrics_LOG("Testing", 0 , metrics, self.metric_ks, self.eval_idx, self.Log_file)
