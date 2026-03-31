import argparse


def parse_args():
    parser = argparse.ArgumentParser() 
    # ============== data_dir ==============    
    parser.add_argument("--root_data_dir", type=str, default="../Dataset")
    parser.add_argument("--dataset", type=str, default="lovingfamily")
    parser.add_argument("--trainset", type=str, default="purchaseTrain")
    parser.add_argument("--validset", type=str, default="purchaseVal")
    parser.add_argument("--testset", type=str, default="purchaseTest") 
    parser.add_argument("--traindate", type=str, default="sessiondateTrain")
    parser.add_argument("--validdate", type=str, default="sessiondateVal")
    parser.add_argument("--testdate", type=str, default="sessiondateTest")
    parser.add_argument("--product_info", type=str, default="product_list")
    parser.add_argument("--model_checkpoint_dir", type=str, default="./experiment_models")
    parser.add_argument("--recent_modelname", type=str, default="recent_model.pth")
    parser.add_argument("--best_modelname", type=str, default="best_model.pth")

    parser.add_argument("--train_data_type", type=str, default="normal")
    parser.add_argument("--test_data_type", type=str, default="normal")


    # ============== seed parameters ==============
    parser.add_argument("--myseed", type=int, default=999)


    # ============== train parameters ==============
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--optimizer", type=str, default='adam')
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--weight_decay", type=float, default=0.000005)
    parser.add_argument("--early_stop_step", type=int, default=5)
    parser.add_argument("--scheduler_code", type=str, default='steplr')#steplr/ reducelr
    #lr_scheduler-StepLR
    parser.add_argument("--decay_step", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.9)
    #lr_scheduler-ReduceLROnPlateau
    parser.add_argument("--factor", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=3)
    

    
    
    # ============== model parameters ==============
    parser.add_argument("--transformer_num_blocks", type=int, default=2)
    parser.add_argument("--transformer_num_heads", type=int, default=8)
    parser.add_argument("--transformer_dropout", type=float, default=0.25)
    parser.add_argument("--transformer_hidden_dropout", type=float, default=0.25)
    
    #for Modalities
    parser.add_argument("--input_dimension", type=int, default=512)
    parser.add_argument("--image_dimension", type=int, default=512)
    parser.add_argument("--text_dimension", type=int, default=4096)
    parser.add_argument("--LLM_dimension", type=int, default=4096)
    parser.add_argument("--hidden_dimension", type=int, default=512)
    
    parser.add_argument("--fusion_num_blocks", type=int, default=2)
    parser.add_argument("--token_num_blocks", type=int, default=2)
    parser.add_argument("--image_num_blocks", type=int, default=2)
    parser.add_argument("--text_num_blocks", type=int, default=2)
    parser.add_argument("--price_num_blocks", type=int, default=2)
    parser.add_argument("--saleprice_num_blocks", type=int, default=2)
    
    parser.add_argument("--fusion_num_heads", type=int, default=8)
    parser.add_argument("--token_num_heads", type=int, default=8)
    parser.add_argument("--image_num_heads", type=int, default=8)
    parser.add_argument("--text_num_heads", type=int, default=8)
    parser.add_argument("--price_num_heads", type=int, default=8)
    parser.add_argument("--saleprice_num_heads", type=int, default=8)

    parser.add_argument("--fusion_dropout", type=float, default=0.2)
    parser.add_argument("--token_dropout", type=float, default=0.2)
    parser.add_argument("--image_dropout", type=float, default=0.3)
    parser.add_argument("--text_dropout", type=float, default=0.3)
    parser.add_argument("--price_dropout", type=float, default=0.2)
    parser.add_argument("--saleprice_dropout", type=float, default=0.2)
    
    parser.add_argument("--token_hidden_dropout", type=float, default=0.2)
    parser.add_argument("--image_hidden_dropout", type=float, default=0.2)
    parser.add_argument("--text_hidden_dropout", type=float, default=0.3)
    parser.add_argument("--price_hidden_dropout", type=float, default=0.2)
    parser.add_argument("--saleprice_hidden_dropout", type=float, default=0.2)
    
    parser.add_argument("--token_hidden_dimension", type=int, default=512)
    parser.add_argument("--image_hidden_dimension", type=int, default=512)
    parser.add_argument("--text_hidden_dimension", type=int, default=512)
    parser.add_argument("--price_hidden_dimension", type=int, default=512)
    parser.add_argument("--saleprice_hidden_dimension", type=int, default=512)

    #intent-aware
    parser.add_argument("--alpha", type=float, default=1) #softmax
    parser.add_argument("--beta_logit", type=float, default=0.8)
    parser.add_argument("--pop_scale", type=float, default=0.5)
    
    parser.add_argument("--output_dimension", type=int, default= 256)
    parser.add_argument('--num_latent', type=int, default=4, help='number of latent tokens')
    
    parser.add_argument("--min_len", type=int, default=1)
    parser.add_argument("--max_len", type=int, default=3)
    parser.add_argument("--y_pad_len", type=int, default=20)
    parser.add_argument("--use_negsamples", action='store_true')
    parser.add_argument("--train_negative_sample_size", type=int, default=100) 
    parser.add_argument("--test_negative_sample_size", type=int, default=100) 
    
    #module
    parser.add_argument("--model_code", type=str, default='sas')#sas/bert/mias/mtst/ours
    parser.add_argument("--use_token", action='store_true')
    parser.add_argument("--use_image", action='store_true') 
    parser.add_argument("--use_text", action='store_true')
    parser.add_argument("--use_LLM", action='store_true')
    parser.add_argument("--use_price", action='store_true')
    parser.add_argument("--use_saleprice", action='store_true')

    parser.add_argument("--use_price_pr", action='store_true')
    parser.add_argument("--use_saleprice_pr", action='store_true')
    
    parser.add_argument("--metric_ks", type=list, default=[5, 10, 20])
              
    
    # ============== switch and logging setting ==============
    parser.add_argument("--worker_number", type=int, default=4)
    parser.add_argument("--is_parallel", type=int, default=1)
    parser.add_argument("--device", type=str, default='cuda')
    parser.add_argument("--device_idx", type=str, default='0')

    parser.add_argument("--label_screen", type=str, default='None')
    parser.add_argument("--use_sampler", action='store_true')
    parser.add_argument("--sample_ratio", type=float, default=0.1)

    args = parser.parse_args()

    return args


# ### Main

if __name__ == '__main__':
    args = parse_args()
