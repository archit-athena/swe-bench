#!/usr/bin/env python3
"""
Patch SWE-bench run_api.py to support local OpenAI-compatible servers
"""

import re

file_path = 'swebench/inference/run_api.py'

with open(file_path, 'r') as f:
    content = f.read()

# 1. Remove choices restriction from argparser
content = re.sub(
    r'(--model_name_or_path.*?)\s+choices=sorted\(list\(MODEL_LIMITS\.keys\(\)\)\),',
    r'\1',
    content,
    flags=re.DOTALL
)

# 2. Add Qwen model to MODEL_LIMITS (after line with gpt-4-0125-preview)
model_limits_addition = '''    "gpt-4-0125-preview": 128_000,
    # Custom local models
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": 32768,
}'''

content = re.sub(
    r'("gpt-4-0125-preview": 128_000,)\n}',
    model_limits_addition,
    content
)

# 3. Add Qwen model to MODEL_COST_PER_INPUT (set to 0 for local)
cost_input_addition = '''    "gpt-4-0125-preview": 0.00001,
    # Custom local models (free)
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": 0.0,
}'''

content = re.sub(
    r'("gpt-4-0125-preview": 0\.00001,)\n}',
    cost_input_addition,
    content
)

# 4. Add Qwen model to MODEL_COST_PER_OUTPUT
cost_output_addition = '''    "gpt-4-0125-preview": 0.00003,
    # Custom local models (free)
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": 0.0,
}'''

content = re.sub(
    r'("gpt-4-0125-preview": 0\.00003,)\n}',
    cost_output_addition,
    content
)

# 5. Modify openai_inference to support custom base_url from environment
openai_setup = '''    openai.api_key = openai_key
    print(f"Using OpenAI key {'*' * max(0, len(openai_key) - 5) + openai_key[-5:]}")
    
    # Support custom OpenAI-compatible servers
    openai_base_url = os.environ.get("OPENAI_API_BASE", None)
    if openai_base_url:
        openai.base_url = openai_base_url
        print(f"Using custom OpenAI base URL: {openai_base_url}")
    
    use_azure = model_args.pop("use_azure", False)'''

content = re.sub(
    r'openai\.api_key = openai_key\n    print\(f"Using OpenAI key.*?\n    use_azure = model_args\.pop\("use_azure", False\)',
    openai_setup,
    content,
    flags=re.DOTALL
)

# 6. Make tokenization more robust for custom models
tokenization_fix = '''def openai_inference(
    test_dataset,
    model_name_or_path,
    output_file,
    model_args,
    existing_ids,
    max_cost,
):
    """
    Runs inference on a dataset using the openai API.

    Args:
    test_dataset (datasets.Dataset): The dataset to run inference on.
    model_name_or_path (str): The name or path of the model to use.
    output_file (str): The path to the output file.
    model_args (dict): A dictionary of model arguments.
    existing_ids (set): A set of ids that have already been processed.
    max_cost (float): The maximum cost to spend on inference.
    """
    # Try to get encoding for model, fall back to cl100k_base for custom models
    try:
        encoding = tiktoken.encoding_for_model(model_name_or_path)
    except KeyError:
        print(f"Model {model_name_or_path} not found in tiktoken, using cl100k_base encoding")
        encoding = tiktoken.get_encoding("cl100k_base")
    
    # Only filter if model has a known limit
    if model_name_or_path in MODEL_LIMITS:
        test_dataset = test_dataset.filter(
            lambda x: gpt_tokenize(x["text"], encoding) <= MODEL_LIMITS[model_name_or_path],
            desc="Filtering",
            load_from_cache_file=False,
        )
    else:
        print(f"No token limit found for {model_name_or_path}, skipping filtering")'''

content = re.sub(
    r'def openai_inference\(.*?\n.*?encoding = tiktoken\.encoding_for_model\(model_name_or_path\)\n    test_dataset = test_dataset\.filter\(.*?\n.*?\n.*?\n.*?\n    \)',
    tokenization_fix,
    content,
    flags=re.DOTALL
)

# 7. Update calc_cost to handle missing models
calc_cost_fix = '''def calc_cost(model_name, input_tokens, output_tokens):
    """
    Calculates the cost of a response from the openai API.

    Args:
    response (openai.ChatCompletion): The response from the API.

    Returns:
    float: The cost of the response.
    """
    # Default to 0 cost for unknown models
    input_cost = MODEL_COST_PER_INPUT.get(model_name, 0.0)
    output_cost = MODEL_COST_PER_OUTPUT.get(model_name, 0.0)
    
    cost = (
        input_cost * input_tokens
        + output_cost * output_tokens
    )
    logger.info(
        f"input_tokens={input_tokens}, output_tokens={output_tokens}, cost={cost:.2f}"
    )
    return cost'''

content = re.sub(
    r'def calc_cost\(model_name, input_tokens, output_tokens\):.*?return cost',
    calc_cost_fix,
    content,
    flags=re.DOTALL
)

# 8. Update main() to support any model starting with known prefixes OR custom models
main_check_fix = '''    if model_name_or_path.startswith("claude"):
        anthropic_inference(**inference_args)
    elif model_name_or_path.startswith("gpt") or model_name_or_path not in MODEL_LIMITS:
        # Use OpenAI inference for gpt models and unknown models (assumes OpenAI-compatible)
        openai_inference(**inference_args)
    else:
        raise ValueError(f"Invalid model name or path {model_name_or_path}")'''

content = re.sub(
    r'if model_name_or_path\.startswith\("claude"\):.*?else:\s+raise ValueError\(f"Invalid model name or path.*?\)',
    main_check_fix,
    content,
    flags=re.DOTALL
)

# Write the patched content
with open(file_path, 'w') as f:
    f.write(content)

print("✅ Successfully patched swebench/inference/run_api.py")
print("   - Removed model choices restriction")
print("   - Added Qwen/Qwen3-Coder-30B-A3B-Instruct support")
print("   - Added OPENAI_API_BASE environment variable support")
print("   - Made tokenization robust for custom models")
print("   - Updated cost calculation for unknown models")
