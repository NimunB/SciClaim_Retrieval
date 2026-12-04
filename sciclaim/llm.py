import importlib.util

from sciclaim.config import get_device, split_revision


# Load a chat model and its tokenizer for local text generation
def load_causal_lm(model_name: str, allow_mps: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = get_device()
    # Some models crash on the Apple GPU, so callers can force those onto CPU
    if device == "mps" and not allow_mps:
        device = "cpu"
    # Half precision halves memory on a GPU; CPUs need full precision
    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32

    # A pinned name carries its Hub revision after an "@"
    model_name, revision = split_revision(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    # On NVIDIA GPUs let accelerate place the weights; otherwise move the model by hand
    use_device_map = device == "cuda" and importlib.util.find_spec("accelerate") is not None
    if use_device_map:
        model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=dtype, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=dtype).to(device)
    model.eval()

    # Generation needs a padding token, and some tokenizers do not define one
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


# Run one chat completion with greedy decoding, so the same input gives the same output
def chat(tokenizer, model, messages: list, max_new_tokens: int, enable_thinking=None, repetition_penalty: float = None) -> str:
    import torch

    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
    # Qwen3 writes out its reasoning unless thinking is switched off
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    try:
        prompt = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        # Tokenizers without a thinking switch reject the extra argument
        template_kwargs.pop("enable_thinking", None)
        prompt = tokenizer.apply_chat_template(messages, **template_kwargs)

    # The chat template has already added any special tokens, so the tokenizer must not add them again
    # The cap is far above any prompt this project builds; cutting a prompt would remove its instructions and answer marker
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192, add_special_tokens=False).to(model.device)
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": False,
    }
    # Discourages the model from repeating itself; only some prompts ask for it
    if repetition_penalty is not None:
        generate_kwargs["repetition_penalty"] = repetition_penalty
    with torch.no_grad():
        outputs = model.generate(**inputs, **generate_kwargs)
    # Decode only the newly generated tokens, not the prompt
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
