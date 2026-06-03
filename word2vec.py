"""
word2vec
"""
import timeit
import datetime
import numpy as np
from sklearn.decomposition import PCA
from gensim.models.keyedvectors import KeyedVectors
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore') 

"""
variables 
""" 
data_name = "CM1-NASA"
path = "./dataset/" + data_name

"""
functions
""" 
class DocSim(object):
    def __init__(self, w2v_model , stopwords=[]):
        self.w2v_model = w2v_model
        self.stopwords = stopwords

    def vectorize(self, doc):
        """Identify the vector values for each word in the given document"""
        doc = str(doc).lower()
        words = [w for w in doc.split(" ") if w not in self.stopwords]
        word_vecs = []
        for word in words:
            try:
                vec = self.w2v_model[word]
                word_vecs.append(vec)
            except KeyError:
                pass
        vector = np.mean(word_vecs, axis=0)

        return vector

    def cosine_sim(self, vecA, vecB):
        """Find the cosine similarity distance between two vectors."""
        csim = np.dot(vecA, vecB) / (np.linalg.norm(vecA) * np.linalg.norm(vecB))
        if np.isnan(np.sum(csim)):
            return 0
        return csim

    def calculate_similarity(self, source_doc, target_doc):
        """Calculates & returns similarity scores between given source document & all
        the target documents."""
        source_vec = self.vectorize(source_doc)
        target_vec = self.vectorize(target_doc)
        sim_score = self._cosine_sim(source_vec, target_vec)
        return sim_score


def readData(data_fn="D:/workshop/RT/data/CM1-NASA/CM1-NASA_le.txt"):
    labels, sequences = [], []
    with open(data_fn, 'r', encoding= 'utf8') as f:
        for line in f:
            label, id, content = line.split("\t")
            if content != "\n":
                labels.append(label)
                sequences.append(" ".join(content.rstrip().lower().split(" ")))
    return sequences, labels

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
elif data_name == 'eTour':# 58 user cases, 116 code classes, 308 correct links
    x, y, z = 58, 366, 17864
elif data_name == 'iTrust':# 131 user cases, 226 code classes(Java), 116 code classes(Jsp), 418(286) correct links(java), 116 correct links(jsp),
#     x, y, z = 131, 665, 69954  
#     x, y, z = 131, 533, 52662 
#     x, y, z = 131, 417, 37466
    x, y, z = 131, 247, 15196
elif data_name == 'EasyClinic_UC_ID':# 30 user cases, 20 interaction diagrams, 63 test cases, 47 class descriptions, 1257 correct links  
    x, y, z = 30, 56, 780
elif data_name == 'EasyClinic_UC_TC':   
    x, y, z = 30, 93, 1890
elif data_name == 'EasyClinic_UC_CC':   
    x, y, z = 30, 123, 2790
elif data_name == 'CCHI':   
    x, y, z = 116, 703, 68092   
elif data_name == 'Modis':   
    x, y, z = 19, 60, 779   
else:
    print('the test data is invalid.')
    
# start experiment
print('start experiment...')
file_path = path + "/{}.txt".format(data_name)
model_path = 'D:/workshop/Sqn2Vec_test/model/GoogleNews-vectors-negative300.bin'
# Domain word2vec model
# model_path = 'E:/model_bin1/word2vec.bin'
stopwords_path = "D:/workshop/Sqn2Vec_test/model/stopwords_en.txt"
print('loading model...')
model = KeyedVectors.load_word2vec_format(model_path, binary = True)
with open(stopwords_path, 'r') as fh:
     stopwords = fh.read().split(",")
print('DocSim...')    
ds = DocSim(model,stopwords = stopwords)
print('Reading Data...')
data_X, data_y = readData()
print('Vectorize Data...')
data_X_vec = np.array([ds.vectorize(data_X[i]) for i in range(y)])
print('Calculate similarity...')
print(data_X_vec)
# PCA construct feature vectors
# pca = PCA(n_components = 300, copy=True, svd_solver = 'full')
# data_X_vec = pca.fit_transform(data_X_vec)
# Calculate cosine similarity of doc_vec
data_doc_vec_sim = np.array([ds.cosine_sim(data_X_vec[n], data_X_vec[m]) for n in range(x) for m in range(x, y)]).reshape(z, 1) 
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