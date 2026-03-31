from pathlib import Path
import pickle
from tqdm import trange
import numpy as np
from numpy import random
import copy
import torch
import torch.nn as nn
import torch.utils.data as data_utils
from torch.nn.utils.rnn import pad_sequence
from copy import deepcopy
from collections import defaultdict
import os
from os import path
import pandas as pd

from utils import *


# ## Dataset

# args, dataset_train, product_list, Log_file, mode='_'
class MyDataset(data_utils.Dataset):
    def __init__(self, args, dataset, product_list, image_list, text_list, description_list, Log_file, mode = "train"):
        self.args = args
        
        self.hm = self.args.dataset =="hm"

        self.data_index = dataset[0]
        self.label_index = dataset[1]
        self.negative_sample_index = dataset[2]
        self.user_count = dataset[3]
        self.buydate = dataset[4]
        if self.hm:
            self.data_info = dataset[5]

        for i in range(self.user_count):
            label_index = self.label_index[i]
            negative_sample_index = self.negative_sample_index[i]
            overlap = set(label_index) & set(negative_sample_index)
            if overlap:
                print(f'Overlap found between label_index and neg_index for user: {overlap}')
                print(f"num of answer: {len(label_index)}, num of neg:{len(negative_sample_index)}")
                
        self.mode = mode
        self.max_len = args.max_len
        self.mask_token = args.num_items + 1
        self.pad_id = 0
        self.y_pad_len = args.y_pad_len
        self.model_code = args.model_code

        #yearmonth
        self.mProducts = product_list
        self.indextoid = product_list.set_index('index')['item_id'].to_dict()

        self.imageset = image_list
        self.textset = text_list
        self.LLMset = description_list
        if 'text' in product_list.columns:
            self.text_list = product_list.set_index('index')['text'].to_dict()
        if self.args.use_price:
            self.priceset = product_list.set_index('index')['price'].to_dict()
        if self.args.use_saleprice:
            self.salepriceset = product_list.set_index('index')['saleprice'].to_dict()
        if self.args.model_code =='ours':
            if self.hm:
                self.purpopset = product_list.set_index('index')['popularity'].to_dict()            
            else:
                self.bropopset = product_list.set_index('index')['browsed_popularity'].to_dict()
                self.purpopset = product_list.set_index('index')['purchased_popularity'].to_dict()            
    
    def __len__(self):
        return self.user_count
    
    def __getitem__(self, idx):
        if self.hm:
            return (self.data_index[idx], self.label_index[idx], self.negative_sample_index[idx], self.data_info[idx])
        else:
            return (self.data_index[idx], self.label_index[idx], self.negative_sample_index[idx])
    
    def collate_fn(self, batch):
        RESULT_DICT = {}
        
        hm = self.args.dataset =='hm'

        #use_image/ use_text/ use_price/ negsamples
        x_list = []
        neg_list = []
        y_list = []
        
        ###PAD###
        x_list_pad = []
        y_list_pad = []
        neg_list_pad = []

        x_index_list = []
        y_index_list = []
        neg_index_list = []

        x_index_list_pad = []
        y_index_list_pad = []
        neg_index_list_pad = []
        
        if self.hm:
            x_price_list, x_saleprice_list = [], []
            x_price_list_pad, x_saleprice_list_pad = [], []

        for sample in batch:
            if self.hm:
                data_index, label_index, negative_sample_index, data_info = sample
            else:
                data_index, label_index, negative_sample_index =sample

            if not data_index:
                print("Error. No browsed items!!")
                data = [0]
            else:
                data = [self.indextoid[i] for i in data_index if i in self.indextoid]
            
            label = [self.indextoid[i] for i in label_index if i in self.indextoid]
            negative_samples = [self.indextoid[i] for i in negative_sample_index if i in self.indextoid]
            
            x_list.append(data)
            y_list.append(label)
            neg_list.append(negative_samples)

            x_index_list.append(data_index)
            y_index_list.append(label_index)
            neg_index_list.append(negative_sample_index)

            if self.hm:
                price_seq = data_info[0]
                sale_seq = data_info[1]

                x_price_list.append(price_seq)
                x_saleprice_list.append(sale_seq)
                
        for i in range(len(x_list)):
            if self.model_code == "bert" or self.model_code == "bertplus":
                #CLOZE
                x_list_pad.append(pad_to_len(x_list[i]+ [self.mask_token], self.max_len+1, self.pad_id))
                x_index_list_pad.append(pad_to_len(x_index_list[i]+ [self.mask_token], self.max_len+1, self.pad_id))
            else:
                #No CLOZE
                x_list_pad.append(pad_to_len(x_list[i], self.max_len, self.pad_id))
                x_index_list_pad.append(pad_to_len(x_index_list[i], self.max_len, self.pad_id))
            if self.hm:
                x_price_list_pad.append(pad_to_len(x_price_list[i], self.max_len, 0.0))
                x_saleprice_list_pad.append(pad_to_len(x_saleprice_list[i], self.max_len, 0.0))
        

        for i in range(len(y_list)):
            y_list_pad.append(pad_to_len(y_list[i], self.y_pad_len, self.pad_id))
            y_index_list_pad.append(pad_to_len(y_index_list[i], self.y_pad_len, self.pad_id))
            #print(y_list_pad)
        
        if self.args.use_negsamples:
            neg_list_pad = neg_list
            neg_index_list_pad = neg_index_list
        else:
            self.neg_pad_len = max(len(seq) for seq in neg_list)
            for i in range(len(neg_list)):
                neg_list_pad.append(pad_to_len(neg_list[i], self.neg_pad_len, self.pad_id))
                neg_index_list_pad.append(pad_to_len(neg_index_list[i], self.neg_pad_len, self.pad_id))
        

               
        RESULT_DICT["X"] = torch.LongTensor(x_list_pad)
        RESULT_DICT["Y"] = torch.LongTensor(y_list_pad)
        RESULT_DICT["neg_list"] = torch.LongTensor(neg_list_pad)

        
        
        #image
        if self.args.use_image:
            RESULT_DICT["x_image"] = get_image_feat(self.imageset, x_list_pad)
            RESULT_DICT["y_image"] = get_image_feat(self.imageset, y_list_pad)

            RESULT_DICT["neg_image"] = get_image_feat(self.imageset, neg_list_pad)

        #text (title + product_type)
        if self.args.use_text:
            if 'text' in self.mProducts.columns:
                RESULT_DICT["x_text"] = get_text_feat(self.text_list, x_index_list_pad, self.textset)
                RESULT_DICT["y_text"] = get_text_feat(self.text_list, y_index_list_pad, self.textset)
                RESULT_DICT["neg_text"] = get_text_feat(self.text_list, neg_index_list_pad, self.textset)
            else:
                RESULT_DICT["x_text"] = get_image_feat(self.textset, x_list_pad)
                RESULT_DICT["y_text"] = get_image_feat(self.textset, y_list_pad)
                RESULT_DICT["neg_text"] = get_image_feat(self.textset, neg_list_pad)
            
        # #LLM
        if self.args.use_LLM:
            if 'text' in self.mProducts.columns:
                RESULT_DICT["x_LLM"] = get_text_feat(self.text_list, x_index_list_pad, self.LLMset)
                RESULT_DICT["y_LLM"] = get_text_feat(self.text_list, y_index_list_pad, self.LLMset)
                RESULT_DICT["neg_LLM"] = get_text_feat(self.text_list, neg_index_list_pad, self.LLMset)
            else:
                RESULT_DICT["x_LLM"] = get_image_feat(self.LLMset, x_list_pad)
                RESULT_DICT["y_LLM"] = get_image_feat(self.LLMset, y_list_pad)
                RESULT_DICT["neg_LLM"] = get_image_feat(self.LLMset, neg_list_pad)

        if self.args.use_price or self.args.use_price_pr:
            if self.hm:
                RESULT_DICT["x_price"] = torch.LongTensor(x_price_list_pad)
            else:
                RESULT_DICT["x_price"] = get_num_feat(self.priceset, x_index_list_pad)
            RESULT_DICT["y_price"] = get_num_feat(self.priceset, y_index_list_pad)

            RESULT_DICT["neg_price"] = get_num_feat(self.priceset,  neg_index_list_pad)
        
        if self.args.use_saleprice or self.args.use_saleprice_pr:
            if self.hm:
                RESULT_DICT["x_saleprice"] = torch.LongTensor(x_saleprice_list_pad)
            else:
                RESULT_DICT["x_saleprice"] = get_num_feat(self.salepriceset, x_index_list_pad)
            RESULT_DICT["y_saleprice"] = get_num_feat(self.salepriceset, y_index_list_pad)

            RESULT_DICT["neg_saleprice"] = get_num_feat(self.salepriceset, neg_index_list_pad)
        
        if self.model_code =='ours':
            if not self.hm:
                RESULT_DICT["y_browsed_pop"] = get_num_feat(self.bropopset, y_index_list_pad)
                RESULT_DICT["neg_browsed_pop"] = get_num_feat(self.bropopset, neg_index_list_pad)
            RESULT_DICT["y_purchased_pop"] = get_num_feat(self.purpopset, y_index_list_pad)
            RESULT_DICT["neg_purchased_pop"] = get_num_feat(self.purpopset, neg_index_list_pad)
        return RESULT_DICT