# +
import argparse
import numpy as np
from parameters import parse_args
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler
import os
from os import path
import multiprocessing

num_cpu = multiprocessing.cpu_count()

threads = num_cpu

os.environ["OMP_NUM_THREADS"] = str(threads)
os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
os.environ["MKL_NUM_THREADS"] = str(threads)
os.environ["NUMEXPR_NUM_THREADS"] = str(threads)

torch.set_num_threads(threads)
torch.set_num_interop_threads(threads)

print(f"Using {threads} CPU threads for computation.")

from scipy.stats import rankdata

from dataloader import *
from model import *
from trainer import *
from utils import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -

# ### Main

if __name__ == '__main__':
    args = parse_args()  
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device_idx
    start_time = time.time()
    
    
    #seed
    fix_random_seed_as(args.myseed)
    
    
    #id-based
    if args.model_code =='sas':
        run_model = 'SASRec'
    elif args.model_code =='bert':
        run_model = 'Bert4Rec'
    elif args.model_code =='mias':
        run_model = 'MiaSRec'
    #multimodal
    elif args.model_code =='mtst':
        run_model = 'MTSTRec'
    elif args.model_code =='bertplus':
        run_model = 'Bert4RecPlus'
    elif args.model_code =='sasplus':
        run_model = 'SASRecPlus'
    elif args.model_code =='ours':
        run_model = 'Ours'
  
    # text_emb_list = [str(item) for item in args.text_embedding.split(',')]
    # text_emb = text_emb_list[0].split('_')
    # args.text_embedding_len = len(text_emb_list)
    
    dir_label = ''
    #LOG
    log_paras = run_model+'_'
    
    if args.use_sampler:
        log_paras+='SAMPLE_'
    if args.use_token:
        log_paras+='TOKEN_'
        dir_label+='TOKEN'
    if args.use_image:
        log_paras+='image_'
        dir_label+='_image'
    if args.use_text:
        log_paras+='TEXT_'
        dir_label+='_TEXT'
    if args.use_LLM:
        log_paras+='LLM_'
        dir_label+='_LLM'
    if args.use_price:
        log_paras+='PRICE_'
        dir_label+='_PRICE'
    if args.use_saleprice:
        log_paras+='DISC_'
    
    log_paras += f'bs_{args.batch_size}' \
                f'_lr_{args.lr}_wd_{args.weight_decay}_ds_{args.decay_step}' \
                f'_dp_{args.transformer_dropout}_hdp_{args.transformer_hidden_dropout}' \
                f'_nl_{args.transformer_num_blocks}_hd_{args.hidden_dimension}_seed_{args.myseed}'
    time_run = time.strftime('-%Y%m%d-%H%M%S', time.localtime())
    args.label_screen = args.label_screen + time_run
    
    Log_file, Log_screen = setuplogger(dir_label, args.dataset, log_paras, time_run)
    Log_file.info(args)
    
    #Read MonthProduct Data
    mProductPath = os.path.join(args.root_data_dir, args.dataset, args.product_info)
    
    with open(mProductPath, "rb") as file:
        product_list = pickle.load(file)

    args.num_items = max(product_list['item_id'])
    
    # max_len = 20 for normal else 3 as default
    if args.train_data_type == "normal" or args.test_data_type == "normal":
        args.max_len = 20

    dataset_train = data_partition(args, 'train', product_list, Log_file)
    dataset_val = data_partition(args, 'valid', product_list, Log_file)
    dataset_test = data_partition(args, 'test', product_list, Log_file)
    Log_file.info("train num: {}, validate num: {}, test num: {}".format(dataset_train[3], dataset_val[3], dataset_test[3]))
     
    
    


    #Read image Data
    if args.use_image:
        image_embedding_list, args.image_dimension = read_emb_file(args, "image_embedding")
    else:
        image_embedding_list = "None"
    
        
    #Read Text Data
    if args.use_text:
        text_embedding_list, args.text_dimension = read_emb_file(args, "text_embedding")
    else:
        text_embedding_list =  "None"


    #Read LLM Data
    if args.use_LLM:
        LLM_embedding_list, args.LLM_dimension = read_emb_file(args, "description_embedding")
    else:
        LLM_embedding_list =  "None"

    ym_list = list(product_list['date'].unique())
    
    if args.use_price_pr or args.use_price:
        product_list['price'] = np.log(product_list['price'])
        if args.use_price_pr:
            for ym in ym_list:
                mask = product_list['date'] == ym
                
                product_list.loc[mask, 'price'] = rankdata(product_list.loc[mask, 'price'], method='average') / mask.sum()
        else:
            scaler = MinMaxScaler()
            product_list['price'] = scaler.fit_transform(product_list[['price']])

    if args.use_saleprice_pr or args.use_saleprice:
        product_list['saleprice'] = np.log(product_list['saleprice'])
        if args.use_saleprice_pr:
            
            for ym in ym_list:
                # Get the mask for the current date
                mask = product_list['date'] == ym
                product_list.loc[mask, 'saleprice'] = rankdata(product_list.loc[mask, 'saleprice'], method='average') / mask.sum()
        else:
            scaler = MinMaxScaler()
            product_list['saleprice'] = scaler.fit_transform(product_list[['saleprice']])

 

    if args.use_sampler:
        sample_ratio = args.sample_ratio
        Log_file.info('Use Sampler...{}%'.format(int(sample_ratio*100)))
        dataset_train = dataset_sampler(dataset_train, Log_file, sample_ratio)
        dataset_val = dataset_sampler(dataset_val, Log_file, sample_ratio)
        dataset_test = dataset_sampler(dataset_test, Log_file, sample_ratio)
        if args.use_negsamples:
            print("use neg")
        
    
    train_set = MyDataset(args, dataset_train, product_list, image_embedding_list, text_embedding_list, LLM_embedding_list, Log_file, mode = 'train') 
    val_set   = MyDataset(args, dataset_val, product_list, image_embedding_list, text_embedding_list, LLM_embedding_list, Log_file, mode = 'eval')
    test_set  = MyDataset(args, dataset_test, product_list, image_embedding_list, text_embedding_list, LLM_embedding_list, Log_file, mode = 'eval')
    
    if num_cpu <= 4:
        num_workers = 2
    else:
        num_workers = 8

    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set, 
        batch_size=args.batch_size,
        collate_fn=train_set.collate_fn,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem
    )

    val_loader = DataLoader(
        val_set, 
        batch_size=args.batch_size,
        collate_fn=val_set.collate_fn,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem
    )

    test_loader = DataLoader(
        test_set, 
        batch_size=1,
        collate_fn=test_set.collate_fn,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem
    )
    
    Log_file.info("Start to Run model {}".format(run_model))
    
    if run_model == 'Bert4Rec':
        model = Bert4Rec(args)
    elif run_model == 'SASRec':
        model = SASRec(args)
    elif run_model == 'MiaSRec':
        model = MiaSRec(args)
    elif run_model == 'MTSTRec':
        model = MTSTRec(args)
    elif run_model == 'Bert4RecPlus':
        model = Bert4RecPlus(args)
    elif run_model == 'SASRecPlus':
        model = SASRecPlus(args)
    elif run_model == 'Ours':
        model = Ours(args)

    Log_file.info("{}".format(model))

    

    # 計算總參數數量
    total_params = sum(p.numel() for p in model.parameters())
    Log_file.info(f"Total number of parameters: {total_params}")
    
    
    # Training                            
    trainer = TransformerTrainer(args, model, train_loader, val_loader, test_loader, Log_file)
    trainer.train()
    trainer.test()
    
    end_time = time.time()
    hour, minu, secon = get_time(start_time, end_time)
    #print('##### (time) all: '+ str(hour)+' hours '+ str(minu)+ ' minutes '+ str(secon)+ 'seconds #####')
    Log_file.info("##### (time) all: {} hours {} minutes {} seconds #####".format(hour, minu, secon))


