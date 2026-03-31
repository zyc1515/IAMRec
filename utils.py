import os
import json
import pickle
import random
import numpy as np
from pathlib import Path
from datetime import date
from collections import defaultdict
import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from sklearn.decomposition import PCA
import numpy as np


# ### Time

def get_time(start_time, end_time):
    time_g = int(end_time - start_time)
    hour = int(time_g / 3600)
    minu = int(time_g / 60) % 60
    secon = time_g % 60
    return hour, minu, secon

# ### Log

def setuplogger(dir_label, datasetname, log_paras, time_run):

    formatter = logging.Formatter("[%(levelname)s %(asctime)s] %(message)s")
    Log_file = logging.getLogger('Log_file')
    Log_screen = logging.getLogger('Log_screen')

    log_path = os.path.join('./logs', datasetname, dir_label)
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    log_file_name = os.path.join(log_path, 'log_' + log_paras + time_run + '.log')
    Log_file.setLevel(logging.INFO)
    Log_screen.setLevel(logging.INFO)

    th = logging.FileHandler(filename=log_file_name, encoding='utf-8')
    th.setLevel(logging.INFO)
    th.setFormatter(formatter)
    Log_file.addHandler(th)

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(formatter)

    Log_screen.addHandler(handler)
    Log_file.addHandler(handler)
    return Log_file, Log_screen


# ### Dataset

def load(file_name):
    with open(file_name, "rb") as f:
        return pickle.load(f)


def save_pickle(dataset,file_path):
    with open(file_path,'wb') as file:
        pickle.dump(dataset,file)


# 建立train/val/test dataset!
def data_partition(args, type, product_list, Log_file):

    if type == 'train':
        data_type = args.train_data_type
        negative_sample_size = args.train_negative_sample_size
        filename = os.path.join(args.root_data_dir, args.dataset, args.trainset)
        datename = os.path.join(args.root_data_dir, args.dataset, args.traindate)
        if args.dataset == "hm":
            infoname = os.path.join(args.root_data_dir, args.dataset, 'x_infoTrain')

    elif type == 'valid':
        data_type = args.test_data_type
        negative_sample_size = args.test_negative_sample_size
        filename = os.path.join(args.root_data_dir, args.dataset, args.validset)
        datename = os.path.join(args.root_data_dir, args.dataset, args.validdate)
        if args.dataset == "hm":
            infoname = os.path.join(args.root_data_dir, args.dataset, 'x_infoVal')
    elif type == 'test':
        data_type = args.test_data_type
        negative_sample_size = args.test_negative_sample_size
        filename = os.path.join(args.root_data_dir, args.dataset, args.testset)
        datename = os.path.join(args.root_data_dir, args.dataset, args.testdate)
        if args.dataset == "hm":
            infoname = os.path.join(args.root_data_dir, args.dataset, 'x_infoTest')
    else:
        print("Error datatype!!")
    
    
    max_len = args.max_len
    rng = np.random.default_rng(args.myseed)

    user_x = []
    user_y = []
    data_info =[]
    
    if args.dataset == "hm":
        f = open(infoname, 'rb')
        session_infos = pickle.load(f)

    itemnumpurchase = 0

    Log_file.info('build dataset...')
    Log_file.info('Filename: {}'.format(filename))
    
    
    f = open(filename, 'rb')
    sessions = pickle.load(f)
    
    for session in sessions:
        user_x.append(session[0])
        user_y.append(session[1])
        
        #maximum item
        max_1 = int(max(session[0]))
        max_2 = int(max(session[1]))
        max_ = max(max_1,max_2)
        itemnumpurchase = max(max_, itemnumpurchase)

    usernum = len(user_x)
    itemnum = itemnumpurchase
    
    Log_file.info('build sessiondate dataset...')
    Log_file.info('Filename: {}'.format(datename))
    
    
    f = open(datename, 'rb')
    sessiondates = pickle.load(f)

    data_x = []
    data_y = []
    data_neg = []
    data_date = []
    for user in range(usernum):

        buydate = sessiondates[user]
        current_ym = buydate
        all_ym = list(product_list['date'].unique())
        for ym in all_ym:
            if (buydate.year >= ym.year) and (buydate.month >= ym.month):
                current_ym = ym
                break
            
        current_product = product_list[product_list['date']==current_ym]
        current_item_to_index = current_product.set_index('item_id')['index'].to_dict()

        x_index = [current_item_to_index [item] for item in user_x[user] if item in current_item_to_index]
        y_index = [current_item_to_index [item] for item in user_y[user] if item in current_item_to_index]
        
        if len(x_index)==0 or len(y_index)==0:
            continue

        if len(x_index) <= max_len:
            data_x.append(x_index)
            data_y.append(y_index)
            data_date.append(sessiondates[user])
            if args.dataset == "hm":
                data_info.append(session_infos[user])
        elif len(x_index) > max_len and data_type != "short":
            length = len(x_index)
            data_x.append(x_index[length-max_len:length])
            data_y.append(y_index)
            data_date.append(sessiondates[user])
            if args.dataset == "hm":
                data_info.append(session_infos[length-max_len:length])
        else:
            continue

        candidateproducts = current_product['index'].to_list()
        if args.use_negsamples:
            samples = []

            must_include = list(set(x_index) - set(y_index))
            available_negatives = list(set(candidateproducts) - set(y_index) - set(x_index))
            
            remaining_needed = negative_sample_size - len(must_include)

            if len(available_negatives) < negative_sample_size:
                Log_file.warning(f'User {user} only has {len(available_negatives)} negative candidates.')

            random_negatives = rng.choice(
                available_negatives,
                size=min(len(available_negatives), remaining_needed),
                replace=False
            ).tolist()

            samples = must_include + random_negatives

        else:
            samples = list(set(candidateproducts) - set(y_index))
        
        data_neg.append(samples)

        
    usernum = len(data_x)
    
    Log_file.info('Total Users: {}'.format(usernum))
    Log_file.info('Total Items: {}'.format(itemnum))
    
    return [data_x, data_y, data_neg, usernum, data_date, data_info]
    
    
    

# -

def read_emb_file(args, file_name):
    EmbPath = os.path.join(args.root_data_dir, args.dataset, file_name)
    with open(EmbPath, "rb") as file:
        embedding_list = pickle.load(file)
    return embedding_list, len(embedding_list[0])

def dataset_sampler(dataset, Log_file, sample_ratio=0.1):
    #[data_x, data_y, usernum, itemnum, data_date]
    
    # 取出原始數據
    data_x, data_y, usernum, itemnum, data_date = dataset
    
    assert usernum == len(data_x) == len(data_y) == len(data_date), "Lengths of data_x, data_y, data_date must match usernum "
 
    # 計算取樣的數量
    sample_size = int(usernum * sample_ratio)
    
        
    Log_file.info('Sample_Size: {}'.format(sample_size))
    
    # 隨機選擇取樣的索引
    sampled_indices = random.sample(range(usernum), sample_size)
    
    # 根據索引取樣新的數據
    sampled_data_x = [data_x[i] for i in sampled_indices]
    sampled_data_y = [data_y[i] for i in sampled_indices]
    sampled_data_date = [data_date[i] for i in sampled_indices]

    
    # 更新 usernum
    new_usernum = sample_size

    
    # 回傳取樣後的 dataset
    sampled_dataset = [sampled_data_x, sampled_data_y, new_usernum, itemnum, sampled_data_date]

    
    return sampled_dataset


def pad_to_len(seq, to_len, padding):
    seq = seq[-to_len:]
    padding_len = to_len - len(seq)
    seq = [padding] * padding_len + seq
    return seq


# ### Trainer

def fix_random_seed_as(random_seed):
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    np.random.seed(random_seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def count_batch_metrics(metric_ks, seqs_len, predictions_batch, answers):
    metrics = {}
    for k in sorted(metric_ks, reverse=True):
        hr = 0.0
        mrr = 0.0
        
        ndcg = 0.0
        precision = 0.0
        recall = 0.0
        f1 = 0.0
        mapscore = 0.0
        

        for l in range(seqs_len):
            dcg = 0.0
            idcg = 0.0
            in_count = 0.0
            map_seq = 0.0
            num_answers = len([a for a in answers[l] if a != 0])
            
            hr_per_answer = []
            mrr_per_answer = []

            
            for answer in answers[l]:
                if answer == 0:  # skip padding
                    continue
                    
                filtered_predictions = [pred for pred in predictions_batch[l] if pred == answer or pred not in answers[l]]
            
                in_count_single = 0.0
                mrr_single = 0.0
                
                for j in range(k):
                    if filtered_predictions[j] == answer:
                        in_count_single = 1.0
                        mrr_single = (1.0 / (j + 1.0))
                        break 
                
                hr_per_answer.append(in_count_single)
                mrr_per_answer.append(mrr_single)

            if len(hr_per_answer) > 0:
                hr += sum(hr_per_answer) / len(hr_per_answer)
                mrr += sum(mrr_per_answer) / len(mrr_per_answer)
            
    
    
            for j in range(k):
                if predictions_batch[l][j] in answers[l]:
                    dcg += (1.0 / np.log2(j + 2.0))
                    in_count += 1
                    map_seq += in_count / (j + 1.0)
        
                    
            for i in range(min(k, num_answers)):
                idcg+= (1.0 / np.log2(i + 2.0))
                
            ndcg += dcg / idcg if idcg > 0 else 0.0
            if (dcg/idcg)>1:
                print(f"ndcg:{(dcg/idcg)}, answers:{answers[l]}, predict:{predictions_batch[l]}")
            precision_seq = in_count / k
            recall_seq = in_count / num_answers
            precision += precision_seq
            recall += recall_seq
            if precision_seq + recall_seq != 0:
                f1 += (2 * precision_seq * recall_seq)/(precision_seq + recall_seq)
            mapscore += map_seq / num_answers
            
            
        metrics['NDCG@%d' % k] = ndcg / seqs_len
        metrics['MRR@%d' % k] = mrr / seqs_len
        metrics['HR@%d' % k] = hr / seqs_len
        metrics['P@%d' % k] = precision / seqs_len
        metrics['R@%d' % k] = recall / seqs_len
        metrics['F1@%d' % k] = f1 / seqs_len
        metrics['MAP@%d' % k] = mapscore / seqs_len

    return metrics

# +
def Metrics_LOG(mode, epoch, metrics, k_list, eval_list, Log_file):
    if mode == "Testing":
        Log_file.info('Testing Result')
    else:
        Log_file.info('Epoch {} : {}'.format(epoch, mode))

    # Convert ks to strings
    k_list = sorted(k_list)

    # Header
    header = "{:<10}".format("Metrics")
    for k in k_list:
        header += "{:<10}".format(str(k))
    Log_file.info(header)

    # Rows
    for eval_name in eval_list:
        row = "{:<10}".format(eval_name)
        for k in k_list:
            row += "{:<10}".format(round(metrics[f"{eval_name}@{k}"], 6))
        Log_file.info(row)
# -

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = trainable_params / total_params
    percentage = ratio * 100
    return total_params, trainable_params, percentage

###dataloader

def get_image_feat(imageset, list_pad):
    embeddings = []
    default_tensor = torch.zeros_like(torch.tensor(imageset[0]))
    for seq in list_pad:
        emb_seq = torch.stack([
            torch.tensor(imageset[i - 1]) if i > 0 else default_tensor
            for i in seq
        ])
        embeddings.append(emb_seq)

    return torch.stack(embeddings, 0)

def get_text_feat(feature_dict, index_list_pad, textual_set, default_value=0):
    embeddings = []
    default_tensor = torch.zeros_like(torch.tensor(textual_set[0]))
    for seq in index_list_pad:
        text_index_list = [feature_dict.get(idx, default_value) for idx in seq]

        emb_seq = torch.stack([
            torch.tensor(textual_set[i - 1]) if i > 0 else default_tensor
            for i in text_index_list
        ])
        embeddings.append(emb_seq)

    return torch.stack(embeddings, 0)

def get_num_feat(feature_dict, index_list_pad, default_value=0):
    feature_tensor_list = []
    for i in range(len(index_list_pad)):
        tmp = torch.tensor([feature_dict.get(idx, default_value) for idx in index_list_pad[i]], dtype=torch.float32)
        feature_tensor_list.append(tmp)
    return torch.stack(feature_tensor_list, dim=0)