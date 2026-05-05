import torch
from tqdm import tqdm
from utils import PromptUtils
import random

def get_query_span(putils, ip_ids):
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

def query_head_wise_attention_score(num_layers, num_heads, attentions, query_span, doc_spans, gold_tool_id, device):
    head_scores = torch.zeros(num_layers, num_heads, device=device)
    for layer_idx, layer_attn in enumerate(attentions):
      scores = layer_attn[0][:, query_span[0]:query_span[1], doc_spans[gold_tool_id][0]:doc_spans[gold_tool_id][1]].mean(dim=(1, 2))

      for head_idx, s in enumerate(scores):
        head_scores[layer_idx][head_idx] = scores[head_idx]

    return head_scores

def select_retrieval_heads(train_queries, model, tokenizer, tools, device, max_heads=20):
    # TODO 3: Head selection
    """
    Identify a subset of attention heads that are most useful for retrieving the correct tool.

    Requirements:
    - Use the same prompt structure as Part-2
    - Use attention patterns(query -> tool) to score heads
    - Aggregate signals across training queries
    - Return "max_heads" heads as (layer, head)

    Notes:
    - You must construct prompts and extract attentions inside this function
    - Avoid hardcoding specific queries or tools
    """

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads

    # accumulate scores per head
    head_scores = torch.zeros(num_layers, num_heads, device=device)
    count = 0

    for qix in tqdm(range(len(train_queries))):
        count += 1
        sample = train_queries[qix]
        question = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        tool_ids = list(tools.keys())
        random.shuffle(tool_ids)
        putils = PromptUtils(
          tokenizer=tokenizer, 
          doc_ids=tool_ids, 
          dict_all_docs=tools,
        )
        item_spans = putils.doc_spans
        doc_lengths = putils.doc_lengths
        map_docname_id = putils.dict_doc_name_id
        map_id_docname = {v:k for k, v in map_docname_id.items()}
        db_lengths_pt = torch.tensor(doc_lengths, device=device)
        gold_tool_id = map_docname_id[gold_tool_name]

        prompt = putils.create_prompt(query=question)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)

        input_ids = inputs.input_ids[0].cpu()
        query_span = get_query_span(putils, input_ids)
        with torch.no_grad():
            attentions = model(**inputs).attentions 

        # Add your head scoring logic after this line
        head_scores += query_head_wise_attention_score(num_layers, num_heads, attentions, query_span, putils.doc_spans, gold_tool_id, device)
        del input_ids
        del inputs
        del attentions

    # TODO: select top heads
    head_scores = head_scores / count
    flat_scores = head_scores.view(-1)
    topk_vals, topk_idx = torch.topk(flat_scores, max_heads)

    selected_heads = [(int(idx // num_heads), int(idx % num_heads)) for idx in topk_idx]
    assert len(selected_heads) == max_heads
    return selected_heads