import torch, re
from functools import lru_cache
from transformers import BertTokenizer
from doctor_offline.ner_model.bilstm_crf import NER
from doctor_offline.ner_model.evaluate import extract_decode

@lru_cache(maxsize=1)
def _bootstrap():
    """只在首次调用时加载一次模型与分词器；后续复用，避免每次请求都加载。"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer(vocab_file=r'E:/Milvus/Milvus/doctor_offline/ner_model/ner_data/bilstm_crf_vocab_aidoc.txt')
    state = torch.load('E:/Milvus/Milvus/doctor_offline/ner_model/model/BiLSTM-CRF-140.bin', map_location=torch.device('cpu'))
    model = NER(**state['init']).to(device)
    model.load_state_dict(state['state'])
    model.eval()
    return tokenizer, model, device

def entity_extract(text: str):
    """返回原始实体列表（与脚本版保持一致），交给上层做分类后处理。"""
    tokenizer, model, device = _bootstrap()
    input_text = ' '.join(list(text))  # 按字加空格
    ids = tokenizer.encode(input_text, add_special_tokens=False, return_tensors='pt')[0]
    ids = ids.to(device).long()
    with torch.no_grad():
        outputs = model.predict(ids)
    return extract_decode(outputs, ''.join(input_text.split()))

if __name__ == '__main__':
    # prediction_result_path = '../structured/noreview/'
    # batch_entity_extract('../unstructured/norecognite')
    text = ("胸痛应该做什么检查？")
    result = entity_extract(text)
    print(result)