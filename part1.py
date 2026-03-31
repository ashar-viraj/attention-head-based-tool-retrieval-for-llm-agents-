import json
from rank_bm25 import BM25Okapi
import csv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def get_tool_data():
    with open('data/tools.json', 'r') as toolFile:
        toolData = json.load(toolFile)

    return toolData

'''
queries: {qid: 0, gold_tool: '', query: ''}
return: {qid: 0, recall@1: 0, recall@5: 0}
'''
def LM_ranker(queries, language_model):
    toolData = get_tool_data()
    model = SentenceTransformer(language_model)
    toolDescriptions = [toolData[toolName] for toolName in toolData]
    toolList = [toolName for toolName in toolData]

    tool_embeddings = model.encode(toolDescriptions)
    query_embeddings = model.encode([query['text'] for query in queries])
    scores = cosine_similarity(query_embeddings, tool_embeddings)
    k = 5
    topk_tools_per_query = np.argsort(scores, axis=1)[:, (-1) * k:]
    result = []
    
    for index, topk_tools in enumerate(topk_tools_per_query):
        top_tools = [toolList[i] for i in topk_tools]
        recall_1 = 0
        recall_5 = 0

        if top_tools[0] == queries[index]['gold_tool_name']:
            recall_1 = 1
            recall_5 = 1
        else:
            for tool in top_tools:
                if tool == queries[index]['gold_tool_name']:
                    recall_5 = 1

        result_value = {
            'qid': queries[index]['qid'],
            'Recall@1': recall_1,
            'Recall@5': recall_5
        }
        result.append(result_value)

    return result

'''
queries: {qid: 0, gold_tool: '', query: ''}
return: {qid: 0, recall@1: 0, recall@5: 0}
'''
def bm25_ranker(queries):
    toolData = get_tool_data()

    toolList = [toolName for toolName in toolData]

    toolDescriptionTokens = [toolData[toolName].split() for toolName in toolData]
    rankingAlgoBM25 = BM25Okapi(toolDescriptionTokens)

    result = []
    for query in queries:
        queryTokens = query['text'].split()
        scores = rankingAlgoBM25.get_scores(queryTokens)

        k = 5
        top_k = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        top_tools = [toolList[i] for i in top_k]
        
        recall_1 = 0
        recall_5 = 0

        if top_tools[0] == query['gold_tool_name']:
            recall_1 = 1
            recall_5 = 1
        else:
            for tool in top_tools:
                if tool == query['gold_tool_name']:
                    recall_5 = 1

        result_value = {
            'qid': query['qid'],
            'Recall@1': recall_1,
            'Recall@5': recall_5
        }
        result.append(result_value)

    return result

def run_experiment(trainData):
    # BM25 (sparse retrieval baseline)
    result_bm25 = bm25_ranker(trainData)
    with open('plots/part1/bm25_record.csv', 'w', newline='') as csvFile:
        writer = csv.writer(csvFile, delimiter=' ', quotechar='"')
        writer.writerow(['qid', 'gold_tool', 'Recall@1', 'Recall@5'])
        for index, data in enumerate(trainData):
            writer.writerow([data['qid'], data['gold_tool_name'], result_bm25[index]['Recall@1'], result_bm25[index]['Recall@5']])

    # msmarco-MiniLM (dense retrieval)
    result_miniLM = LM_ranker(trainData, "sentence-transformers/msmarco-MiniLM-L-6-v3")
    with open('plots/part1/miniLM_record.csv', 'w', newline='') as csvFile:
        writer = csv.writer(csvFile, delimiter=' ', quotechar='"')
        writer.writerow(['qid', 'gold_tool', 'Recall@1', 'Recall@5'])
        for index, data in enumerate(trainData):
            writer.writerow([data['qid'], data['gold_tool_name'], result_miniLM[index]['Recall@1'], result_miniLM[index]['Recall@5']])

    # UAE-large-v1 (dense retrieval)
    result_uaeLM = LM_ranker(trainData, "WhereIsAI/UAE-Large-V1")
    with open('plots/part1/uaeLM_record.csv', 'w', newline='') as csvFile:
        writer = csv.writer(csvFile, delimiter=' ', quotechar='"')
        writer.writerow(['qid', 'gold_tool', 'Recall@1', 'Recall@5'])
        for index, data in enumerate(trainData):
            writer.writerow([data['qid'], data['gold_tool_name'], result_uaeLM[index]['Recall@1'], result_uaeLM[index]['Recall@5']])

def main():
    with open('data/train_queries.json', 'r') as trainFile:
        trainData = json.load(trainFile)
    run_experiment(trainData)

if __name__ == '__main__':
    main()