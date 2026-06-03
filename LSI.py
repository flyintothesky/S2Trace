"""
LSI
"""
import timeit
import datetime
import numpy as np
from gensim import corpora, models, similarities
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore') 


"""
variables 
""" 
data_name = "EasyClinic_UC_CC"
path = "./dataset/" + data_name

"""
functions
""" 
def load_corpus(file_name):
    """load sequences and their labels"""
    labels, sequences = [], []
    with open(file_name, 'r', encoding= 'utf8') as f:
        for line in f:
            label, content = line.split("\t")
            if content != "\n":
                labels.append(label)
                sequences.append(content.rstrip().split(" "))
    return sequences, labels

def GenDictandCorpus(documents):
    texts = [[word for word in str(document).lower().split()] for document in documents]
    dictionary = corpora.Dictionary(texts)
    corpus = [dictionary.doc2bow(text) for text in texts]

    return dictionary, corpus

def Tfidf(documents):
    dictionary, corpus = GenDictandCorpus(documents)
    # initialize a model
    tfidf = models.TfidfModel(corpus)
    # Transforming vectors
    corpus_tfidf = tfidf[corpus]

    return corpus_tfidf

def LSI(documents):
    dictionary, corpus = GenDictandCorpus(documents)
    corpus_tfidf = Tfidf(documents)
    # initialize an LSI transformation
    lsi = models.LsiModel(corpus_tfidf, id2word=dictionary, num_topics=17)
    corpus_lsi = lsi[corpus_tfidf]

    return corpus_tfidf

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
elif data_name == 'Modis':   
    x, y, z = 19, 60, 779   
elif data_name == 'eTour':# 58 user cases, 116 code classes, 308 correct links
    x, y, z = 58, 366, 17864
elif data_name == 'iTrust':# 131 user cases, 226 code classes(Java), 116 code classes(Jsp), 418(286) correct links(java), 116 correct links(jsp),
#     x, y, z = 131, 665, 69954  
#     x, y, z = 131, 533, 52662 
#     x, y, z = 131, 417, 37466
#     x, y, z = 131, 247, 15196
      x, y, z = 131, 247, 15196
elif data_name == 'EasyClinic_UC_CC':# 30 user cases, class descriptions, 1257 correct links    
    x, y, z = 30, 123, 2790 
else:
    print('the test data is invalid.')
    
# start experiment
file_path = path + "/{}.txt".format(data_name)
data_X, data_y = load_corpus(file_path)
# LSI model
lsi = LSI(data_X)

# print("lsi :",lsi )
# Simlarity Matrix
index = similarities.MatrixSimilarity(lsi)
# print("index :",index[lsi[2]][1])

# Calculate cosine similarity of doc_vec
data_doc_vec_sim = np.array([index[lsi[n]][m] for n in range(x) for m in range(x, y)]).reshape(z, 1) 
print(data_doc_vec_sim)
# Built Labels:1:link,0:not link
data_y_sim = [[0, 1][data_y[n] == data_y[m]] for n in range(x) for m in range(x, y)]

best_fscore = 0.0
# for t in np.arange(0.0, 1.00, 0.001):
#     pred_labels = [int(s > t) for s in data_doc_vec_sim]
#     fscore = f1_score(data_y_sim, pred_labels)
#     best_fscore = max(fscore, best_fscore)
# Threshold learning
for t in np.arange(0.0, 1.0, 0.001):
    pred_labels = [int(s > t) for s in data_doc_vec_sim]
    precision, recall, F1_Score = evaluate_performance(pred_labels)
    print(t, precision, recall, F1_Score) 
    fscore = f1_score(data_y_sim, pred_labels)
    best_fscore = max(fscore, best_fscore)    
print("best_fscore: {}".format(best_fscore)) 
# Finish experiment
end_date_time = datetime.datetime.now()
end_time = timeit.default_timer()
print("start date time: {} and end date time: {}".format(start_date_time, end_date_time))
print("runtime: {}(s)".format(round(end_time - start_time, 2)))
