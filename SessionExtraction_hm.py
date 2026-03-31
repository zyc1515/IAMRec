import os
import csv
import pickle
import glob
import shutil
import datetime
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoModel, AutoFeatureExtractor, AutoTokenizer
import torch
from PIL import Image

# === Config ===
dname = "hm"
dataset_path = "./Dataset"

image_root = os.path.join(dataset_path, dname, "Images_Ori")
flat_image_dir = os.path.join(dataset_path, dname, "Images")
os.makedirs(flat_image_dir, exist_ok=True)


# === Utility ===
def adjust_id(x):
    x = str(x)
    return x.zfill(10) if len(x) < 10 else x

def save_obj(obj, name):
    with open(f'{dataset_path}/{dname}/{name}', 'wb') as f:
        pickle.dump(obj, f)


# === Load Data ===
articles = pd.read_csv(f'{dataset_path}/{dname}/articles.csv')
transactions = pd.read_csv(f'{dataset_path}/{dname}/transactions_train.csv')

# === Preprocessing ===
articles.fillna("None", inplace=True)
articles['article_id'] = articles['article_id'].apply(adjust_id)
articles = articles[articles['product_type_no']==272]
transactions['article_id'] = transactions['article_id'].apply(adjust_id)
transactions['t_dat'] = pd.to_datetime(transactions['t_dat'])

# === Filter Transactions by Date ===
transactions = transactions[transactions['t_dat'] >= '2019-01-01']

valid_article_ids = set(transactions['article_id'])
articles = articles[articles['article_id'].isin(valid_article_ids)]

'''
# === Match Articles with Images ===
all_image_paths = glob.glob(os.path.join(image_root, '**', '*.jpg'), recursive=True)
image_path_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in all_image_paths}

articles['image_path_original'] = articles['article_id'].map(image_path_dict)
articles = articles.dropna(subset=['image_path_original'])
'''

# === Build indexDictionary ===
article_ids = articles['article_id'].tolist()
indexDictionary = {article_id: idx+1 for idx, article_id in enumerate(article_ids)}
articles['id'] = articles['article_id'].map(indexDictionary)
articles = articles.sort_values("id").reset_index(drop=True)

transactions = transactions[transactions['article_id'].isin(indexDictionary.keys())].copy()
transactions['id'] = transactions['article_id'].map(indexDictionary)
'''
with open(f'{dataset_path}/{dname}/id_rename_hm.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['article_id', 'id'])
    for k, v in indexDictionary.items():
        writer.writerow([k, v])


#  Copy Valid Images and Get Image Embeddings
model_name = "google/vit-base-patch16-224-in21k"
extractor = AutoFeatureExtractor.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to("cuda")  # GPU

def get_image_embedding(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = extractor(images=image, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()  # Back to CPU
    except Exception as e:
        print(f"Error with {image_path}: {e}")
        return None


image_emb = []
for _, row in tqdm(articles.iterrows(), total=len(articles), desc="Embedding images"):
    src = row['image_path_original']
    new_id = row['id']
    dst = os.path.join(flat_image_dir, f"{new_id}.jpg")
    shutil.copyfile(src, dst)
    emb = get_image_embedding(dst)
    if emb is None:
        print(f"Wrong embedding for {dst}")
        break
    image_emb.append(emb)

save_obj(image_emb, "image_embedding")


# Get price and saleprice

transactions['month'] = transactions['t_dat'].dt.to_period('M').astype(str)

monthly_stats = transactions.groupby(['id', 'month'])['price'].agg(
    price='max',
    saleprice='mean'
).reset_index()

monthly_stats = monthly_stats.sort_values(by=['id', 'month']).reset_index(drop=True)

monthly_popularity = (
    transactions.groupby(['id', 'month'])
    .size()
    .reset_index(name='popularity')
)

monthly_stats = monthly_stats.merge(monthly_popularity, on=['id', 'month'], how='left')


print(monthly_stats.head())

save_obj(monthly_stats, "product_list")

'''
# Get sessions

price_dict = {(row.id, row.month): row.price for row in monthly_stats.itertuples(index=False)}
saleprice_dict = {(row.id, row.month): row.saleprice for row in monthly_stats.itertuples(index=False)}

grouped = transactions.groupby('customer_id')

result = []
sessionsdate = []
x_info = []
x_price = []
x_saleprice = []

for customer_id, group in grouped:
    group = group.sort_values(by='t_dat')
    last_t_dat = group['t_dat'].iloc[-1]
    last_month = last_t_dat.to_period('M')

    seq_items = group[group['t_dat'] != last_t_dat][['id', 't_dat']]
    ans_items = group[group['t_dat'] == last_t_dat]['id'].tolist()

    if seq_items.empty or not ans_items:
        continue

    seq_pop_list = []
    seq_price_list = []
    seq_saleprice_list = []

    for _, row in seq_items.iterrows():
        item_id = row['id']
        item_month = row['t_dat'].to_period('M')

        if item_month == last_month:
            lookup_month = (row['t_dat'] - pd.offsets.MonthBegin(1)).to_period('M')
        else:
            lookup_month = item_month

        lookup_month_str = str(lookup_month)

        # === Try normal lookup first ===
        key = (item_id, lookup_month_str)

        # === If not found, search backwards month by month ===
        back_month = lookup_month
        while key not in pop_dict and key not in price_dict and key not in saleprice_dict:
            # step back one month
            back_month = (back_month - 1).to_timestamp().to_period('M')
            key = (item_id, str(back_month))

            # hard stop to prevent infinite loops (e.g., if item never appears)
            if back_month < pd.Period("2019-01", freq="M"):  
                break

        # === Fetch values, with safe defaults ===
        pop_value = pop_dict.get(key, 0.0)
        price_value = price_dict.get(key, 0.0)
        saleprice_value = saleprice_dict.get(key, 0.0)

        seq_pop_list.append(pop_value)
        seq_price_list.append(price_value)
        seq_saleprice_list.append(saleprice_value)

    result.append([seq_items['id'].tolist(), ans_items])
    x_price.append(seq_price_list)
    x_saleprice.append(seq_saleprice_list)
    sessionsdate.append(last_t_dat)

count = 0
count2 = 0
filtered_result = []
filtered_sessiondate = []
filtered_x_price = []
filtered_x_saleprice = []

for i, (seq, ans) in tqdm(enumerate(result)):

    len_1 = len(ans)
    ans2 = list(set(ans))
    len_2 = len(ans2)

    if len_1 != len_2:
        count += 1

    if len_2 > 50:
        count2 += 1
        ans2 = ans2[-50:]

    filtered_result.append([seq, ans2])
    filtered_sessiondate.append(sessionsdate[i])
    filtered_x_price.append(x_price[i])
    filtered_x_saleprice.append(x_saleprice[i])

print(count)
print(count2)

# ### Divide into Train/ Val/ Test

sorted_sessions_dates = sorted(filtered_sessiondate)
total_sessions = len(filtered_sessiondate)

dateTrain = datetime.datetime(2020, 7, 1, 0, 0, 0, 0)
dateVal = datetime.datetime(2020, 9, 1, 0, 0, 0, 0)

purchaseTrain, purchaseVal, purchaseTest = [], [], []
sessiondateTrain, sessiondateVal, sessiondateTest = [], [], []
x_infoTrain, x_infoVal, x_infoTest = [], [], []

for i in tqdm(range(len(filtered_result))):
    ts = filtered_sessiondate[i]
    info_tuple = [
        filtered_x_price[i],
        filtered_x_saleprice[i]
    ] 
    if ts < dateTrain:
        purchaseTrain.append(filtered_result[i])
        x_infoTrain.append(info_tuple)
        sessiondateTrain.append(ts)

    elif ts < dateVal:
        purchaseVal.append(filtered_result[i])
        x_infoVal.append(info_tuple)
        sessiondateVal.append(ts)

    else:
        purchaseTest.append(filtered_result[i])
        x_infoTest.append(info_tuple)
        sessiondateTest.append(ts)
        
print(f'train len = {len(purchaseTrain)}')
print(f'val len = {len(purchaseVal)}')
print(f'test len = {len(purchaseTest)}')
# -
save_obj(sessiondateTrain, 'sessiondateTrain')
save_obj(sessiondateVal, 'sessiondateVal')
save_obj(sessiondateTest, 'sessiondateTest')

save_obj(purchaseTrain, 'purchaseTrain')
save_obj(purchaseVal, 'purchaseVal')
save_obj(purchaseTest, 'purchaseTest')

save_obj(x_infoTrain, 'x_infoTrain')
save_obj(x_infoVal, 'x_infoVal')
save_obj(x_infoTest, 'x_infoTest')
'''

# Get Text Embedding

text_info = articles.drop_duplicates(subset=['id', 'colour_group_name', 'section_name', 'detail_desc']).copy()
text_info['text'] = text_info['colour_group_name'] + ' ' + text_info['section_name'] + ' ' + text_info['detail_desc']

info_list = list(text_info['text'])

save_obj(info_list, 'text_list')

from sentence_transformers import SentenceTransformer

model_name="sentence-transformers/all-mpnet-base-v2"
embedder = SentenceTransformer(model_name, device="cpu")

# -------------------------------------------------------------------
def encode_texts(texts, batch_size=64):

    emb_list = []

    # batch encoding
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # encode batch → tensor shape (B, 768)
        emb = embedder.encode(
            batch,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        # convert each row to list[float], same as LLaMA
        for row in emb:
            emb_list.append(row.cpu().tolist())

    return emb_list                               

with open(f'{dataset_path}/{dname}/text_list', 'rb') as f:
    strings = pickle.load(f)

print("First item:", strings[0])
print("Object type:", type(strings))
print("Element type:", type(strings[0]))

emb_list = encode_texts(strings)

save_obj(emb_list, 'text_embedding')

print(len(articles))
print(len(info_list))
print(len(emb_list))

'''
