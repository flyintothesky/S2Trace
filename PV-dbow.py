"""
represent a sequence in form of items and sequential patterns (SPs),
learn sequence vectors using Doc2Vec from tokens and SPs simultaneously
use PCA re-built features
"""
import math
import timeit
import operator
import datetime
import subprocess
import numpy as np
from string import digits
from sklearn.decomposition import PCA
from gensim.models import Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore') 


"""
variables 
""" 
data_name = "GANNT"
path = "./dataset/" + data_name
minSup = 0.05
gap = 4 # 0: any gap or >0: use gap constraint
dim = 64

"""
functions
""" 
def mine_SPs(file_seq, minSup, gap, file_seq_items_sp):
    """mine SPs from sequences"""
    subprocess.run("sp_miner/sp_miner.exe -dataset {} -minsup {} -gap {} -seqsymsp {}".
                   format(file_seq, minSup, gap, file_seq_items_sp))

def load_seq_items_SPs(file_name):
    """load sequences in form of both items and SPs and their labels"""
    labels, sequences = [], []
    with open(file_name, 'r', encoding= 'utf8') as f:
        for line in f:
            label, content = line.split("\t")
            if content != "\n":
                labels.append(label)
                sequences.append(content.rstrip().split(" "))
    return sequences, labels

def deal_seq_items_SPs(deal_doc, source_doc, target_doc):
    """convert sequences in form of both items and SPs to verify format"""
    deal_f = open(deal_doc, 'w+', encoding = 'utf8')
    source_doc_f = open(source_doc, 'r', encoding = 'utf8')
    len_bw=0
    sour_list=[]
    for aw in source_doc_f.readlines():
        bw=list(aw.split('\t'))
        sour_list.append(bw)
        len_bw += 1
    tar_list=[]
    target_doc_f = open(target_doc, 'r', encoding = 'utf8')
    for a in target_doc_f.readlines():
        b=list(a.split('\t'))
        tar_list.append(b)
    try:
        j = 0 
        for i in range(len_bw):
            remove_digits = str.maketrans('', '', digits)
            tar = tar_list[j][1].translate(remove_digits)
            if sour_list[i][0] == tar_list[j][0] and sour_list[i][2].strip() == tar.strip():
                artifact_input = str(tar_list[j][0]) + '\t' + str(tar_list[j][1]).strip('\n')
                deal_f.write(artifact_input+'\n') 
                j += 1 
            else:
                artifact_input = str(sour_list[i][0]) + '\t' + str(tar_list[j - 1][1]).strip('\n')
                deal_f.write(artifact_input+'\n') 
    except:
        artifact_input = str(sour_list[i][0]) + '\t' + str(tar_list[j - 1][1]).strip('\n')
        deal_f.write(artifact_input+'\n')            

def assign_sequence_id(sequences):
    """create a sequence id to each sequence"""
    sequences_with_ids = []
    for idx, val in enumerate(sequences):
        sequence_id = "s_{}".format(idx)
        sequences_with_ids.append(TaggedDocument(val, [sequence_id]))
    return sequences_with_ids
    
def doc_cosine_sim(vecA, vecB):
    """Find the cosine similarity distance between two vectors"""
    csim = np.dot(vecA, vecB) / (np.linalg.norm(vecA) * np.linalg.norm(vecB))
    return csim

"""
experiment
"""     
start_date_time = datetime.datetime.now()
start_time = timeit.default_timer()

# config test data for experiment
if data_name == 'GANNT':# 17 high-level requirements, 69 low-level requirements, 68 correct links
    x, y, z = 17, 86, 1173
elif data_name == 'CM1-NASA':# 22 high-level requirements, 53 low-level requirements, 45 correct links
    x, y, z = 22, 90, 1496  
elif data_name == 'eTour':# 58 user cases, 116 code classes, 308 correct links
    x, y, z = 58, 366, 17864
elif data_name == 'iTrust':# 131 user cases, 226 code classes(Java), 116 code classes(Jsp), 418(286) correct links(java), 116 correct links(jsp),
#     x, y, z = 131, 665, 69954  
#     x, y, z = 131, 533, 52662 
#     x, y, z = 131, 417, 37466
    x, y, z = 131, 247, 15196
#     x, y, z = 131, 549, 54758
elif data_name == 'EasyClinic_UC_ID':# 30 user cases, 20 interaction diagrams, 63 test cases, 47 class descriptions, 1257 correct links  
    x, y, z = 30, 56, 780
elif data_name == 'EasyClinic_UC_TC':   
    x, y, z = 30, 93, 1890
elif data_name == 'EasyClinic_UC_CC':   
    x, y, z = 30, 123, 2790
   
elif data_name == 'Modis':   
    x, y, z = 19, 60, 779  
else:
    print('the test data is invalid.')
    
# start experiment
print("### sp_doc2vec_sim, data: {}, minSup={}, gap={}, dim={} ###".format(data_name, minSup, gap, dim))
# mine SPs and associate each sequence with a set of items and SPs
in_seq = path + "/{}.txt".format(data_name)
print('in_seq:', in_seq)
out_seq_items_sp = path + "/{}_seq_items_sp_{}_{}.txt".format(data_name, minSup, gap)
print('out_seq_items_sp:', out_seq_items_sp)
mine_SPs(in_seq, minSup, gap, out_seq_items_sp)
# load sequences in the form of both items and SPs
data_path = path + "/{}_seq_items_sp_{}_{}.txt".format(data_name, minSup, gap)
# create SPs data for Doc2vec
in_seq_s = path + "/{}_s.txt".format(data_name)
data_path_sp = path + "/{}_seq_items_sp_{}_{}_sp.txt".format(data_name, minSup, gap)
print('data_path_sp:', data_path_sp)
print('in_seq_s:', in_seq_s)
print('data_path:', data_path)
deal_seq_items_SPs(data_path_sp, in_seq_s, data_path)
# load SPs data
data_X, data_y = load_seq_items_SPs(in_seq)
# assign a sequence id to each sequence
data_sen_X = assign_sequence_id(data_X)
# learn sequence vectors using Doc2Vec (PV-DM) from both items and SPs
d2v_dbow = Doc2Vec(vector_size = dim, min_count = 0, workers = 16, dm = 0, epochs = 80)
d2v_dbow.build_vocab(data_sen_X)
d2v_dbow.train(data_sen_X, total_examples = d2v_dbow.corpus_count, epochs = d2v_dbow.iter)
data_vec_sim = [d2v_dbow.docvecs[idx] for idx in range(len(data_sen_X))]
del d2v_dbow  # delete unneeded model memory

# PCA construct feature vectors
pca = PCA(n_components = 'mle', copy=True, svd_solver = 'full')
data_vec_sim = pca.fit_transform(data_vec_sim)
# np.savetxt('D:/vv.txt',data_vec_sim) 
# Vh = pca.components_
# print(Vh.shape)

# source_data_vec_sim = data_vec_sim[:17]
# target_data_vec_sim = data_vec_sim[17:]
# u, s, Vh = np.linalg.svd(target_data_vec_sim ,full_matrices=0,compute_uv=1)
# print('Vh',Vh.shape)
# print('s:',s.shape)
# print('u:',u.shape)

# Calculate cosine similarity of doc_vec
data_doc_vec_sim = np.array([doc_cosine_sim(data_vec_sim[n], data_vec_sim[m]) for n in range(x) for m in range(x, y)]).reshape(z, 1) 
# Built Labels:1:link,0:not link
data_y_sim = [[0, 1][data_y[n] == data_y[m]] for n in range(x) for m in range(x, y)]


def evaluate_performance(data_doc_vec_sim):
    right_num_1 = 0
    wrong_num_1 = 0
    count_1 = 0
    right_num_0 = 0
    wrong_num_0 = 0
    count_0 = 0
    F1_Score = 0.0
    precision = 0.0
    recall = 0.0
    for i in range(z):
        if data_y_sim[i] == 1:
           count_1 += 1
           if data_doc_vec_sim[i] == data_y_sim[i]:
               right_num_1 += 1
           else:
               wrong_num_1 += 1
        else:
            count_0 += 1
            if data_doc_vec_sim[i] == data_y_sim[i]:
               right_num_0 += 1
            else:
               wrong_num_0 += 1
#     print('link:',count_1)
#     print('not-link:',count_0)
#     print('FP:', wrong_num_1)
#     print('TP:', right_num_1)
#     print('FN:', wrong_num_0)
#     print('TN:', right_num_0)
    FP = wrong_num_1
    TP = right_num_1
    FN = wrong_num_0
    TN = right_num_0
    try:
        precision = TP / (TP + FP)
        recall = TP / (TP + FN)
        F1_Score = 2 * precision * recall / (precision + recall)
    except ZeroDivisionError as e:
        print('ZeroDivisionError:', e)
    return precision, recall, F1_Score

best_fscore = 0.0

# for t in np.arange(0.0, 1.00, 0.005):
#     pred_labels = [int(s > t) for s in data_doc_vec_sim]
#     fscore = f1_score(data_y_sim, pred_labels)
#     best_fscore = max(fscore, best_fscore)
 
for t in np.arange(0.0, 0.9, 0.01):
    pred_labels = [int(s > t) for s in data_doc_vec_sim]
    precision, recall, F1_Score = evaluate_performance(pred_labels)
    print(t, precision, recall, F1_Score)     
    fscore = f1_score(data_y_sim, pred_labels)
    best_fscore = max(fscore, best_fscore)
    
print("best_fscore: {}".format(best_fscore)) 
# print("best_precision: {}".format(best_precision)) 
# print("best_recall: {}".format(best_recall))  

end_date_time = datetime.datetime.now()
end_time = timeit.default_timer()
print("start date time: {} and end date time: {}".format(start_date_time, end_date_time))
print("runtime: {}(s)".format(round(end_time - start_time, 2)))
