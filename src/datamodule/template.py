import tiktoken
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union, Literal

from utils.logging import get_logger

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


logger = get_logger(__name__)


@dataclass
class DatasetAttr:
    formatting: Optional[Literal["alpaca", "sharegpt"]] = "alpaca"
    prompt: Optional[str] = "instruction"
    query: Optional[str] = "input"
    response: Optional[str] = "output"
    history: Optional[str] = None
    messages: Optional[str] = "conversations"
    role: Optional[str] = "from"
    content: Optional[str] = "value"


@dataclass
class Template:
    prefix: List[Union[str, Dict[str, str]]]
    prompt: List[Union[str, Dict[str, str]]]
    system: str
    sep: List[Union[str, Dict[str, str]]]
    stop_words: List[str]
    use_history: bool
    efficient_eos: bool
    post_prompt: Optional[List[Union[str, Dict[str, str]]]] = None
    replace_eos: bool = False

    def encode_oneturn(
        self,
        tokenizer: "PreTrainedTokenizer",
        query: str,
        resp: str,
        history: Optional[List[Tuple[str, str]]] = None,
        system: Optional[str] = None
    ) -> Tuple[List[int], List[int]]:
        """
        返回单轮对话的 (prompt_ids, answer_ids)
        """
        system, history = self._format(query, resp, history, system)
        encoded_pairs = self._encode(tokenizer, system, history)
        prompt_ids = []
        for query_ids, resp_ids in encoded_pairs[:-1]:
            prompt_ids += query_ids + resp_ids
        prompt_ids, answer_ids = prompt_ids + encoded_pairs[-1][0], encoded_pairs[-1][1]
        return prompt_ids, answer_ids

    def encode_multiturn(
        self,
        tokenizer: "PreTrainedTokenizer",
        query: str,
        resp: str,
        history: Optional[List[Tuple[str, str]]] = None,
        system: Optional[str] = None
    ) -> List[Tuple[List[int], List[int]]]:
        system, history = self._format(query, resp, history, system)
        return self._encode(tokenizer, system, history)

    def _format(
        self,
        query: str,
        resp: str,
        history: Optional[List[Tuple[str, str]]] = None,
        system: Optional[str] = None
    ) -> Tuple[str, List[Tuple[str, str]]]:
        final_system = system or self.system
        history = history if (history and self.use_history) else []
        history = history + [(query, resp)]
        return final_system, history

    def _get_special_ids(
        self,
        tokenizer: "PreTrainedTokenizer"
    ) -> Tuple[List[int], List[int]]:
        if tokenizer.bos_token_id is not None and getattr(tokenizer, "add_bos_token", True):
            bos_ids = [tokenizer.bos_token_id]
        else:
            bos_ids = []

        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must have an eos_token_id.")

        if self.efficient_eos:
            eos_ids = []
        else:
            eos_ids = [tokenizer.eos_token_id]

        return bos_ids, eos_ids

    def _encode(
        self,
        tokenizer: "PreTrainedTokenizer",
        system: str,
        history: List[Tuple[str, str]]
    ) -> List[Tuple[List[int], List[int]]]:
        bos_ids, eos_ids = self._get_special_ids(tokenizer)
        sep_ids = self._convert_inputs_to_ids(tokenizer, context=self.sep)
        post_prompt_ids = self._convert_inputs_to_ids(tokenizer, context=self.post_prompt) if self.post_prompt else []

        encoded_pairs = []
        for turn_idx, (query, resp) in enumerate(history):
            if turn_idx == 0:
                prefix_content = self.prefix if self.prefix else [""]
                prefix_ids = self._convert_inputs_to_ids(tokenizer, context=prefix_content, system=system)
                if prefix_ids:
                    prefix_ids = bos_ids + prefix_ids + sep_ids
                else:
                    prefix_ids = bos_ids
            else:
                prefix_ids = sep_ids + bos_ids

            query_ids = self._convert_inputs_to_ids(
                tokenizer,
                context=self.prompt,
                query=query,
                idx=str(turn_idx + 1)
            )
            resp_ids = self._convert_inputs_to_ids(tokenizer, context=[resp])

            full_resp = resp_ids + post_prompt_ids
            if not self.efficient_eos:
                full_resp += eos_ids

            encoded_pairs.append((prefix_ids + query_ids, full_resp))

        return encoded_pairs

    def _convert_inputs_to_ids(
        self,
        tokenizer: "PreTrainedTokenizer",
        context: List[Union[str, Dict[str, str]]],
        system: Optional[str] = None,
        query: Optional[str] = None,
        idx: Optional[str] = None
    ) -> List[int]:
        if isinstance(getattr(tokenizer, "tokenizer", None), tiktoken.Encoding):
            kwargs = dict(allowed_special="all")
        else:
            kwargs = dict(add_special_tokens=False)

        token_ids = []
        for elem in context:
            if isinstance(elem, str):
                text = elem
                if system is not None:
                    text = text.replace("{{system}}", system)
                if query is not None:
                    text = text.replace("{{query}}", query)
                if idx is not None:
                    text = text.replace("{{idx}}", idx)
                if text.strip():
                    tokens = tokenizer.encode(text, **kwargs)
                    token_ids.extend(tokens)
            elif isinstance(elem, dict) and "token" in elem:
                token_str = elem["token"]
                token_id = tokenizer.convert_tokens_to_ids(token_str)
                if token_id == tokenizer.unk_token_id:
                    raise ValueError(f"Unknown token: {token_str}")
                token_ids.append(token_id)
            else:
                raise ValueError(f"Invalid element in context: {elem}")

        return token_ids


@dataclass
class Llama2Template(Template):
    def _encode(
        self,
        tokenizer: "PreTrainedTokenizer",
        system: str,
        history: List[Tuple[str, str]]
    ) -> List[Tuple[List[int], List[int]]]:
        bos_ids, eos_ids = self._get_special_ids(tokenizer)
        post_prompt_ids = self._convert_inputs_to_ids(tokenizer, context=self.post_prompt) if self.post_prompt else []

        encoded_pairs = []
        for turn_idx, (query, resp) in enumerate(history):
            if turn_idx == 0:
                query_text = self.prefix[0].replace("{{system}}", system) + query
            else:
                query_text = query

            query_ids = self._convert_inputs_to_ids(tokenizer, context=self.prompt, query=query_text)
            resp_ids = self._convert_inputs_to_ids(tokenizer, context=[resp])
            full_resp = resp_ids + post_prompt_ids
            if not self.efficient_eos:
                full_resp += eos_ids

            encoded_pairs.append((bos_ids + query_ids, full_resp))
        return encoded_pairs


# 存储所有模板
templates: Dict[str, Template] = {}


def register_template(
    name: str,
    prefix: List[Union[str, Dict[str, str]]],
    prompt: List[Union[str, Dict[str, str]]],
    system: str,
    sep: List[Union[str, Dict[str, str]]],
    stop_words: Optional[List[str]] = None,
    use_history: bool = True,
    efficient_eos: bool = False,
    post_prompt: Optional[List[Union[str, Dict[str, str]]]] = None,
    replace_eos: bool = False
) -> None:
    """
    注册一个新模板
    """
    template_class = Llama2Template if "llama2" in name else Template
    templates[name] = template_class(
        prefix=prefix,
        prompt=prompt,
        system=system,
        sep=sep,
        stop_words=stop_words or [],
        use_history=use_history,
        efficient_eos=efficient_eos,
        post_prompt=post_prompt,
        replace_eos=replace_eos
    )


def get_template_and_fix_tokenizer(
    name: str,
    tokenizer: "PreTrainedTokenizer"
) -> Template:

    if tokenizer.eos_token_id is None:
        tokenizer.eos_token = "</s>"
        logger.info(f"Add eos token: {tokenizer.eos_token}")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f"Add pad token: {tokenizer.pad_token}")

    if name is None:
        return None

    template = templates.get(name)
    assert template is not None, f"Template '{name}' does not exist."

    # 添加 stop_words 作为 special tokens
    new_special_tokens = [sw for sw in template.stop_words if sw not in tokenizer.additional_special_tokens]
    if new_special_tokens:
        tokenizer.add_special_tokens({
            "additional_special_tokens": new_special_tokens
        }, replace_additional_special_tokens=False)
        logger.info(f"Add special tokens: {new_special_tokens}")

    if template.replace_eos and template.stop_words:
        target_eos = template.stop_words[0]
        if tokenizer.eos_token != target_eos:
            tokenizer.eos_token = target_eos
            logger.info(f"Replace eos token with: {target_eos}")

    return template


register_template(
    name="alpaca",
    prefix=["{{system}}"],
    prompt=["### Instruction:\n{{query}}\n\n### Response:\n"],
    system=(
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
    ),
    sep=["\n\n"]
)

register_template(
    name="aquila",
    prefix=["{{system}}"],
    prompt=["Human: {{query}}###Assistant:"],
    system=(
        "A chat between a curious human and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the human's questions."
    ),
    sep=["###"],
    stop_words=["</s>"],
    efficient_eos=True
)

register_template(
    name="baichuan",
    prefix=["{{system}}"],
    prompt=[{"token": "<reserved_102>"}, "{{query}}", {"token": "<reserved_103>"}],
    system="",
    sep=[],
    efficient_eos=True
)

register_template(
    name="baichuan2",
    prefix=["{{system}}"],
    prompt=[{"token": "<reserved_106>"}, "{{query}}", {"token": "<reserved_107>"}],
    system="",
    sep=[],
    efficient_eos=True
)

register_template(
    name="openba",
    prefix=["{{system}}"],
    prompt=[{"token": "<S>"}, "{{query}}", {"token": "<extra_id_0>"}],
    system="",
    sep=[]
)

register_template(
    name="belle",
    prefix=["{{system}}"],
    prompt=["Human: {{query}}\n\nBelle: "],
    system="",
    sep=["\n\n"]
)

register_template(
    name="bluelm",
    prefix=["{{system}}"],
    prompt=[{"token": "[|Human|]:"}, "{{query}}", {"token": "[|AI|]:"}],
    system="",
    sep=[]
)

register_template(
    name="chatglm2",
    prefix=[{"token": "[gMASK]"}, {"token": "sop"}, "{{system}}"],
    prompt=["[Round {{idx}}]\n\n问：{{query}}\n\n答："],
    system="",
    sep=["\n\n"],
    efficient_eos=True
)

register_template(
    name="chatglm3",
    prefix=[{"token": "[gMASK]"}, {"token": "sop"}, {"token": "<|system|>"}, "\n", "{{system}}"],
    prompt=[{"token": "<|user|>"}, "\n", "{{query}}", {"token": "<|assistant|>"}],
    system=(
        "You are ChatGLM3, a large language model trained by Zhipu.AI. "
        "Follow the user's instructions carefully. Respond using markdown."
    ),
    sep=[],
    stop_words=["<|user|>", "<|observation|>"],
    efficient_eos=True
)

register_template(
    name="deepseek",
    prefix=["{{system}}"],
    prompt=["### Instruction:\n{{query}}\n\n### Response:\n"],
    system=(
        "You are an AI programming assistant, utilizing the Deepseek Coder model, "
        "developed by Deepseek Company, and you only answer questions related to computer science. "
        "For politically sensitive questions, security and privacy issues, "
        "and other non-computer science questions, you will refuse to answer."
    ),
    sep=["\n", {"token": "<|EOT|>"}, "\n\n"],
    stop_words=["<|EOT|>"],
    efficient_eos=True
)

register_template(
    name="default",
    prefix=["{{system}}"],
    prompt=["Human: {{query}}\nAssistant:"],
    system=(
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions."
    ),
    sep=["\n"]
)

register_template(
    name="falcon",
    prefix=["{{system}}"],
    prompt=["User: {{query}}\nFalcon:"],
    system="",
    sep=["\n"],
    efficient_eos=True
)

register_template(
    name="intern",
    prefix=["{{system}}"],
    prompt=[{"token": "<|User|>:"}, "{{query}}", {"token": "<eoh>"}, "\n", {"token": "<|Bot|>:"}],
    system="",
    sep=[{"token": "<eoa>"}, "\n"],
    stop_words=["<eoa>"],
    efficient_eos=True
)

register_template(
    name="llama2",
    prefix=["<<SYS>>\n{{system}}\n<</SYS>>\n\n"],
    prompt=["[INST] {{query}} [/INST]"],
    system=(
        "You are a helpful, respectful and honest assistant. "
        "Always answer as helpfully as possible, while being safe. "
        "Your answers should not include any harmful, unethical, "
        "racist, sexist, toxic, dangerous, or illegal content. "
        "Please ensure that your responses are socially unbiased and positive in nature.\n\n"
        "If a question does not make any sense, or is not factually coherent, "
        "explain why instead of answering something not correct. "
        "If you don't know the answer to a question, please don't share false information."
    ),
    sep=[]
)

register_template(
    name="llama2_zh",
    prefix=["<<SYS>>\n{{system}}\n<</SYS>>\n\n"],
    prompt=["[INST] {{query}} [/INST]"],
    system="You are a helpful assistant. 你是一个乐于助人的助手。",
    sep=[]
)

register_template(
    name="mistral",
    prefix=["{{system}}"],
    prompt=["USER: {{query}} ASSISTANT:"],
    system=(
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions."
    ),
    sep=[" "]
)

register_template(
    name="openchat",
    prefix=["{{system}}"],
    prompt=["GPT4 Correct User: {{query}}", {"token": "<|end_of_turn|>"}, "GPT4 Correct Assistant:"],
    system="",
    sep=[{"token": "<|end_of_turn|>"}],
    stop_words=["<|end_of_turn|>"],
    efficient_eos=True
)

register_template(
    name="qwen",
    prefix=[{"token": "<|im_start|>"}, "system\n{{system}}"],
    prompt=[{"token": "<|im_start|>"}, "user\n{{query}}", {"token": "<|im_end|>"}, "\n", {"token": "<|im_start|>"}, "assistant\n"],
    system="You are a helpful assistant.",
    sep=[{"token": "<|im_end|>"}, "\n"],
    stop_words=["<|im_end|>"],
    efficient_eos=True
)

register_template(
    name="starchat",
    prefix=[{"token": "<|system|>"}, "\n{{system}}"],
    prompt=[{"token": "<|user|>"}, "\n{{query}}", {"token": "<|end|>"}, "\n", {"token": "<|assistant|>"}],
    system="",
    sep=[{"token": "<|end|>"}, "\n"],
    stop_words=["<|end|>"],
    efficient_eos=True
)

register_template(
    name="vanilla",
    prefix=[],
    prompt=["{{query}}"],
    system="",
    sep=[],
    use_history=False
)

register_template(
    name="xverse",
    prefix=["{{system}}"],
    prompt=["Human: {{query}}\n\nAssistant: "],
    system="",
    sep=[]
)

register_template(
    name="yayi",
    prefix=[{"token": "<|System|>"}, ":\n{{system}}"],
    prompt=[{"token": "<|Human|>"}, ":\n{{query}}\n\n", {"token": "<|YaYi|>"}, ":"],
    system=(
        "You are a helpful, respectful and honest assistant named YaYi "
        "developed by Beijing Wenge Technology Co.,Ltd. "
        "Always answer as helpfully as possible, while being safe.  "
        "Your answers should not include any harmful, unethical, "
        "racist, sexist, toxic, dangerous, or illegal content. "
        "Please ensure that your responses are socially unbiased and positive in nature.\n\n"
        "If a question does not make any sense, or is not factually coherent, "
        "explain why instead of answering something not correct. "
        "If you don't know the answer to a question, please don't share false information."
    ),
    sep=["\n\n"],
    stop_words=["<|End|>"]
)

register_template(
    name="zephyr",
    prefix=[{"token": "<|system|>"}, "\n{{system}}", {"token": "</s>"}],
    prompt=[{"token": "<|user|>"}, "\n{{query}}", {"token": "</s>"}, {"token": "<|assistant|>"}],
    system="You are a friendly chatbot who always responds in the style of a pirate",
    sep=[]
)

register_template(
    name="ziya",
    prefix=["{{system}}"],
    prompt=[{"token": "<human>"}, ":{{query}}\n", {"token": "<bot>"}, ":"],
    system="",
    sep=["\n"]
)


register_template(
    name="qwen3",
    prefix=[],
    prompt=[
        "<|im_start|>user\n{{query}}<|im_end|>\n<|im_start|>assistant\n"
    ],
    system="<|im_start|>system\n{{system}}<|im_end|>\n",
    sep=["\n"],
    stop_words=["<|im_end|>"],
    efficient_eos=False,
    replace_eos=True,
    use_history=True
)