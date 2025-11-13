import json
from pathlib import Path

def build_vocab():
    """
    处理json文件，读取key，并存入txt文件（UTF-8）
    """
    with open('ner_data/char_to_id.json', mode='r', encoding='utf-8') as f:
        char_to_id = json.load(f)

    unique_words = list(char_to_id.keys())[1:-1]
    unique_words.insert(0, '[UNK]')
    unique_words.insert(0, '[PAD]')

    Path('ner_data').mkdir(parents=True, exist_ok=True)
    # 指定 encoding='utf-8'，必要时可加 newline='\n'
    with open('ner_data/bilstm_crf_vocab_aidoc.txt', 'w', encoding='utf-8') as file:
        for word in unique_words:
            file.write(word + '\n')

if __name__ == '__main__':
    build_vocab()
