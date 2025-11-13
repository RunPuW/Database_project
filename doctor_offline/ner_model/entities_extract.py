import re, torch
from bilstm_crf import NER
from evaluate import extract_decode  # 你现有的解码器
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === 1) 读“训练时用的”字符词表（每行一个字符 / 特殊符号）===
VOCAB_TXT = "ner_data/bilstm_crf_vocab_aidoc.txt"
with open(VOCAB_TXT, "r", encoding="utf-8") as f:
    vocab = [w.strip() for w in f if w.strip()]
char2id = {c: i for i, c in enumerate(vocab)}
UNK_ID = char2id.get("[UNK]", 0)

def to_ids(s: str):
    return [char2id.get(ch, UNK_ID) for ch in s]

# 简单断句 + 滑窗，避免超长
SENT_SPLIT = re.compile(r"(?<=[。！？；?!\n])")
def chunk_text(text, max_len=256, stride=200):
    spans, start = [], 0
    for sent in SENT_SPLIT.split(text):
        if not sent:
            continue
        if len(sent) <= max_len:
            spans.append((start, start+len(sent), sent))
        else:
            i = 0
            while i < len(sent):
                sub = sent[i:i+max_len]
                spans.append((start+i, start+i+len(sub), sub))
                if i + max_len >= len(sent): break
                i += stride
        start += len(sent)
    return spans

# === 2) 加载模型（eval 模式）===
ckpt = torch.load('model/BiLSTM-CRF-700.bin', map_location='cpu')
model = NER(**ckpt['init']).to(device)
model.load_state_dict(ckpt['state'])
model.eval()

@torch.no_grad()
def entity_extract(text: str, max_len=256, stride=200):
    spans = chunk_text(text, max_len=max_len, stride=stride)
    all_tags = ["O"] * len(text)   # 先占位
    for st, ed, seg in spans:
        ids = torch.tensor(to_ids(seg), dtype=torch.long, device=device)   # ★ 这里是 1D (L,)
        tag_ids = model.predict(ids)                                       # CRF 返回标签 id 序列
        # 如果你有 id2label（训练时的标签表），映射成字符串；否则 extract_decode 通常能吃 id
        all_tags[st:ed] = tag_ids
    return extract_decode(all_tags, text)

# demo
if __name__ == "__main__":
    txt = "房室结消融和起搏器植入作为反复发作或难治性心房内折返性心动过速的替代疗法"
    print(entity_extract(txt))
