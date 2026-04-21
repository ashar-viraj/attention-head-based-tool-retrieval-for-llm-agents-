'''
Part 2: are we lost in the middle?

Goal:
    - visualize the attention from the query to gold document based on the distance between them
    - use attention as a metric to rank documents for a query 
'''
import gc
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
import json 
import time
import pandas as pd
from tqdm import tqdm
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import os
from utils import load_model_tokenizer, PromptUtils, get_queries_and_items
from collections import defaultdict
import csv

# -------------------------
# Do NOT change
# -------------------------
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) 
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def write_result_to_csv(result):
  with open("plots/plot2/part2_result.csv", "w", newline="") as f:
      writer = csv.DictWriter(
          f,
          fieldnames=["qid", "gold_position", "gold_score", "gold_rank", "total_score"]
      )
      writer.writeheader()
      writer.writerows(result)

def query_to_docs_attention(attentions, query_span, doc_spans):
    """
    attentions: tuple(num_layers) of [1, heads, N, N]
    query_span: (start, end)
    doc_spans: list of (start, end)
    """
    # TODO 1: implement to get final query to doc attention stored in doc_scores - DONE

    # Aggregate attention scores over all heads in all layers
    scores = torch.zeros((len(doc_spans), len(attentions)), device=attentions[0].device)

    for idx in range(len(doc_spans)):
      for layer_idx in range(len(attentions)):
        # Attention score for each tool per layer
        scores[idx][layer_idx] = attentions[layer_idx][:, :, query_span[0]:query_span[1], doc_spans[idx][0]:doc_spans[idx][1]].mean()
    
    doc_scores = torch.zeros(len(doc_spans), device=attentions[0].device)
    for idx in range(len(doc_spans)):
      # Attention score for each tool aggregated over all layers
      doc_scores[idx] = scores[idx].mean()

    return doc_scores


def analyze_gold_attention(result, save_path="plots/plot2/gold_attention_plot.png"):
    # TODO 2: visualize graph - DONE
    """
    input -> result: list of dicts with keys:
                        - gold_position
                        - gold_score
                        - gold_rank
    GOAL: Using the results data, generate a visualization that shows how attention to the gold tool varies with its position in the prompt.

    Requirements:
        - The plot should clearly illustrate whether position affects attention.
        - Save the plot as an image file under folder plot2.
        - You are free to choose how to aggregate and visualize the data.
    """
    df = pd.DataFrame(result)

    positions = sorted(df["gold_position"].unique())
    grouped = df.groupby("gold_position")["gold_score"]
    mean = grouped.mean()
    std = grouped.std()
    count = grouped.count()

    mean_values = [mean[p] for p in positions]
    std_values = [std[p] for p in positions]
    count_values = [count[p] for p in positions]

    errors = np.array(std_values) / np.sqrt(count_values)

    plt.figure()
    plt.errorbar(
        positions,
        mean_values,
        yerr=errors,
        fmt='.-',
        capsize=3
    )

    plt.xlabel("Gold Tool Position")
    plt.ylabel("Mean Attention Score")
    plt.title("Gold Position vs Mean Attention Score (with Error Bars After Processing 5000 Queries)", wrap=True)
    plt.grid(True)

    plt.savefig(save_path)
    plt.close()

    write_result_to_csv(result)

def get_query_span(putils, ip_ids):
    # TODO 3: Query span - DONE
    """
    Identify the token span corresponding to the query.
    Note: you are free to add/remove args in this function
    """

    prompt_query_prefix = putils.prompt_prefix + \
                putils.all_docs_info_string + \
                putils.prompt_seperator + \
                putils.add_text1 + \
                putils.prompt_seperator + \
                "Query: "
    
    prompt_query_suffix = "\nCorrect tool_id:" + \
                          putils.prompt_suffix
    
    prefix_len = len(putils.tokenizer(prompt_query_prefix, add_special_tokens = False).input_ids)
    suffix_len = len(putils.tokenizer(prompt_query_suffix, add_special_tokens = False).input_ids)

    st_idx = prefix_len - 1
    end_idx = len(ip_ids) - suffix_len

    return (st_idx, end_idx + 1)

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=64)
parser.add_argument('--model', type=str, default="meta-llama/Llama-3.2-1B-Instruct")
parser.add_argument('--top_heads', type=int, default=20)
parser.add_argument("--debug", action="store_true", help="Enable debug mode")
args = parser.parse_args()


if __name__ == '__main__':
    seed_all(seed=args.seed)
    model_name = args.model
    device = "cuda:0"
    
    tokenizer, model = load_model_tokenizer(model_name=model_name, device=device, dtype=torch.float16)
    num_heads = model.config.num_attention_heads
    num_layers = model.config.num_hidden_layers
    d = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    num_key_value_groups = num_heads//model.config.num_key_value_heads
    softmax_scaling=d**-0.5
    train_queries, test_queries, tools = get_queries_and_items()
 

    print("---- debug print start ----")
    print(f"seed: {args.seed}, model: {model_name}")
    print("model.config._attn_implementation: ", model.config._attn_implementation)

    dict_head_freq = {}
    df_data = []
    avg_latency = []
    count = 0
    start_time = time.time()
    results = []
    for qix in tqdm(range(len(test_queries))):
        #print(f"Iteration: {qix + 1} and Count: {count + 1}")
        sample =  test_queries[qix]
        qid = sample["qid"]
        question = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        count += 1
        # --------------------
        # Do Not change the shuffling here
        # --------------------
        num_dbs = len(tools)
        shuffled_keys = list(tools.keys())
        random.shuffle(shuffled_keys)

        putils = PromptUtils(
            tokenizer=tokenizer, 
            doc_ids=shuffled_keys, 
            dict_all_docs=tools,
            )
        item_spans = putils.doc_spans
        doc_lengths = putils.doc_lengths
        map_docname_id = putils.dict_doc_name_id
        map_id_docname = {v:k for k, v in map_docname_id.items()}
        db_lengths_pt = torch.tensor(doc_lengths, device=device)
        
        gold_tool_id = map_docname_id[gold_tool_name]

        prompt = putils.create_prompt(query=question)
        inputs = tokenizer(prompt, return_tensors = "pt", add_special_tokens = False).to(device)

        #if args.debug and qix < 5:
        #ip_ids = inputs.input_ids[0].cpu()
        #print("-------"*5)
        #print(prompt)
        #print("-------"*5)
        #print("---- doc1 ----")
        #print(tokenizer.decode(ip_ids[item_spans[0][0]: item_spans[0][1]]))
        #print("---- lastdoc ----")
        #print(tokenizer.decode(ip_ids[item_spans[-1][0]: item_spans[-1][1]]))
        #print("-------"*5)


        with torch.no_grad():
            attentions = model(**inputs, output_hidden_states=False).attentions
        #     '''
        #         attentions - tuple of length = # layers
        #         attentions[0].shape - [1, h, N, N] : first layer's attention matrix for h heads
        #     '''

        ip = inputs.input_ids[0].cpu()
        query_span = get_query_span(putils, ip)

        doc_scores = query_to_docs_attention(attentions, query_span, item_spans)

        # print("Doc Scores: ")
        # for idx, key in enumerate(shuffled_keys):
        #   print(f"Tool: {key}, Score: {doc_scores[idx]}")

        # TODO: find gold_rank- rank of gold tool in doc_scores
        # TODO: find gold_score - score of gold tool

        gold_rank = torch.argsort(doc_scores)[gold_tool_id] + 1
        gold_score = doc_scores[gold_tool_id]
        
        results.append({
                "qid": qid,
                "gold_position": gold_tool_id,
                "gold_score": gold_score.item(),
                "gold_rank": gold_rank.item(),
                "total_score": doc_scores.sum().item()
            })
        #print(f"Gold Tool Position: {gold_tool_id}")
        # print(f"Gold Tool: {gold_tool_name} -- Gold Rank: {gold_rank}")
        #print(f"Gold Score: {gold_score}")
        #print(f"Attention Shape: {attentions[-1].shape}")
        #print(prompt)
        
        del inputs
        del attentions
        del ip
        del doc_scores

    # TODO: calucalte recall@1, recall@5 metric and print at end of loop - DONE
    recall_1 = sum(1 for r in results if r["gold_rank"] == 1) / len(results)
    recall_5 = sum(1 for r in results if r["gold_rank"] <= 5) / len(results)
    print("-------"*5)
    print(f"Recall @1: {recall_1}")
    print(f"Recall @5: {recall_5}")

    analyze_gold_attention(results)