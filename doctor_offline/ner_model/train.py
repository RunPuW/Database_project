# train.py - 训练脚本
import torch
import torch.optim as optim
import numpy as np
from torch.nn.utils.rnn import pad_sequence
from datasets import load_from_disk
from transformers import BertTokenizer
from evaluate import evaluate
from bilstm_crf import NER

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad_batch_inputs(data, labels, tokenizer):
    """
    修复后的批次填充函数
    关键：确保长度计算与实际token数量一致
    """
    data_inputs, data_length, data_labels = [], [], []

    for data_input, data_label in zip(data, labels):
        # 对输入句子进行编码
        data_input_encode = tokenizer.encode(
            data_input,
            return_tensors='pt',
            add_special_tokens=False
        )


        data_input_encode = data_input_encode.squeeze(0)

        actual_length = data_input_encode.size(0)

        if len(data_label) != actual_length:
            print(f"警告：输入长度({actual_length}) != 标签长度({len(data_label)})")
            print(f"原文: {data_input}")
            print(f"编码: {tokenizer.convert_ids_to_tokens(data_input_encode.tolist())}")
            # 根据实际情况调整标签长度
            if len(data_label) > actual_length:
                data_label = data_label[:actual_length]
            else:
                # 如果标签更短，用O标签填充（根据你的需求调整）
                data_label = data_label + [0] * (actual_length - len(data_label))

        data_input_encode = data_input_encode.to(device)
        data_inputs.append(data_input_encode)
        data_length.append(actual_length)
        data_labels.append(torch.tensor(data_label, dtype=torch.long, device=device))

    # 按照长度从大到小排序
    sorted_index = np.argsort(-np.asarray(data_length))

    sorted_inputs, sorted_labels, sorted_length = [], [], []
    for index in sorted_index:
        sorted_inputs.append(data_inputs[index])
        sorted_labels.append(data_labels[index])
        sorted_length.append(data_length[index])

    # 默认batch_first=False，输出 [seq_len, batch_size]
    pad_inputs = pad_sequence(
        sorted_inputs,
        batch_first=False,  # 与BiLSTM的期望一致
        padding_value=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    )

    # 调试信息（训练稳定后可删除）
    if torch.rand(1).item() < 0.01:  # 1%的概率打印，避免刷屏
        print(f"\n=== Batch Info ===")
        print(f"Batch size: {len(sorted_inputs)}")
        print(f"Padded shape: {pad_inputs.shape}")  # 应该是 [max_len, batch_size]
        print(f"Length range: {min(sorted_length)} ~ {max(sorted_length)}")
        print(f"First 3 lengths: {sorted_length[:3]}")
        print("==================\n")

    return pad_inputs, sorted_labels, sorted_length


label_to_index = {"O": 0, "B-dis": 1, "I-dis": 2, "B-sym": 3, "I-sym": 4}


def train():
    # 读取训练集
    train_data = load_from_disk('ner_data/bilstm_crf_data_aidoc_cleaned')['train']

    # tokenizer
    tokenizer = BertTokenizer(vocab_file='ner_data/bilstm_crf_vocab_aidoc.txt')

    # 🔧 修复5：确认vocab_size
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    print(f"Pad token id: {tokenizer.pad_token_id}")

    # 构建模型
    model = NER(
        vocab_size=tokenizer.vocab_size,
        label_num=len(label_to_index)
    ).to(device)

    # 批次大小
    batch_size = 16

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=3e-5)

    # 训练轮数
    num_epoch = 700

    # train history
    train_history_list = []
    valid_history_list = []

    def start_train(data_inputs, data_labels, tokenizer):
        """
        训练函数，增加异常处理
        """
        try:
            # 对数据进行填充补齐
            pad_inputs, sorted_labels, sorted_length = pad_batch_inputs(
                data_inputs, data_labels, tokenizer
            )

            pad_inputs = pad_inputs.to(device)

            assert pad_inputs.dim() == 2, f"输入应该是2维，实际: {pad_inputs.shape}"
            assert pad_inputs.size(1) == len(sorted_labels), \
                f"批次大小不匹配: {pad_inputs.size(1)} vs {len(sorted_labels)}"

            # 计算损失
            loss = model(pad_inputs, sorted_labels, sorted_length)

            # 梯度清零
            optimizer.zero_grad()

            # 反向传播
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            # 更新参数
            optimizer.step()

            # 统计损失值
            nonlocal total_loss
            total_loss += loss.item()

        except RuntimeError as e:
            print(f"\n 运行时错误:")
            print(f"   错误信息: {e}")
            print(f"   批次大小: {len(data_inputs)}")
            print(f"   输入样例: {data_inputs[0][:50]}...")
            print(f"   标签样例: {data_labels[0][:20]}...")
            raise

    for epoch in range(num_epoch):
        total_loss = 0.0

        # 设置模型为训练模式
        model.train()

        train_data.map(
            start_train,
            input_columns=['data_inputs', 'data_labels'],
            batched=True,
            batch_size=batch_size,
            fn_kwargs={'tokenizer': tokenizer},
            desc=f'Epoch {epoch + 1}/{num_epoch}'
        )

        avg_loss = total_loss / len(train_data) * batch_size
        print(f'Epoch {epoch + 1}/{num_epoch} - Loss: {avg_loss:.4f}')

        # 评估训练数据
        model.eval()
        with torch.no_grad():
            train_eval_result = evaluate(model, tokenizer, train_data)

        train_eval_result.append(avg_loss)
        train_history_list.append(train_eval_result)

        # 保存模型
        if (epoch + 1) % 10 == 0:  # 每10个epoch保存一次
            model.save_model(f'model/BiLSTM-CRF-{epoch + 1}.bin')
            print(f'Model saved at epoch {epoch + 1}')


if __name__ == '__main__':
    train()

 

# import torch
# import torch.optim as optim
# import numpy as np
# import pandas as pd
# from torch.nn.utils.rnn import pad_sequence
# from datasets import load_from_disk
# from transformers import BertTokenizer
# from evaluate import evaluate
#
# from bilstm_crf import NER
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#
# def pad_batch_inputs(data, labels, tokenizer):
#
#     # 函数需要返回一个按照内容长度从大到小排序过的，sentence 和 label, 还要返回 sentence 长度
#     # 将批次数据的输入和标签值分开，并计算批次的输入长度
#     data_inputs, data_length, data_labels = [], [], []
#     for data_input, data_label in zip(data, labels):
#
#         # 对输入句子进行编码
#         data_input_encode = tokenizer.encode(data_input,
#                                              return_tensors='pt',
#                                              add_special_tokens=False)
#         data_input_encode = data_input_encode.to(device)
#         data_inputs.append(data_input_encode.squeeze())
#
#         # 去除多余空格，计算句子长度
#         data_input = ''.join(data_input.split())
#         data_length.append(len(data_input))
#
#         # 将标签转换为张量
#         data_labels.append(torch.tensor(data_label, device=device))
#
#     # 对一个批次的内容按照长度从大到小排序，符号表示降序
#     sorted_index = np.argsort(-np.asarray(data_length))
#
#     # 根据长度的索引进行排序
#     sorted_inputs, sorted_labels, sorted_length = [], [], []
#     for index in sorted_index:
#         sorted_inputs.append(data_inputs[index])
#         sorted_labels.append(data_labels[index])
#         sorted_length.append(data_length[index])
#
#     # 对张量进行填充，使其变成长度一样的张量
#     print(sorted_inputs, )
#     pad_inputs = pad_sequence(sorted_inputs)
#     print(pad_inputs)
#
#     return pad_inputs, sorted_labels, sorted_length
#
#
# label_to_index = {"O": 0, "B-dis": 1, "I-dis": 2, "B-sym": 3, "I-sym": 4}
#
#
# def train():
#     # 读取训练集
#     train_data = load_from_disk('ner_data/bilstm_crf_data_aidoc')['train']
#
#     # tokenizer
#     tokenizer = BertTokenizer(vocab_file='ner_data/bilstm_crf_vocab_aidoc.txt')
#
#     # 构建模型
#     model = NER(vocab_size=tokenizer.vocab_size, label_num=len(label_to_index)).to(device)#.cuda(device)
#
#     # 批次大小
#     batch_size = 16
#     # 优化器
#     optimizer = optim.AdamW(model.parameters(), lr=3e-5)
#     # 训练轮数
#     num_epoch = 700
#
#     # train history
#     train_history_list = []
#
#     # valid history
#     valid_history_list = []
#
#     def start_train(data_inputs, data_labels, tokenizer):
#         # 对数据进行填充补齐
#         pad_inputs, sorted_labels, sorted_length = pad_batch_inputs(data_inputs, data_labels, tokenizer)
#         pad_inputs = pad_inputs.to(device)
#
#         # 计算损失
#         loss = model(pad_inputs, sorted_labels, sorted_length)#实际调用的是NER中forward函数
#
#         # 梯度清零
#         optimizer.zero_grad()
#
#         # 反向传播
#         loss.backward()
#
#         # 更新参数
#         optimizer.step()
#
#         # 统计损失值
#         nonlocal total_loss
#         total_loss += loss.item()
#
#
#     for epoch in range(num_epoch):
#         # total_loss
#         total_loss = 0.0
#
#         train_data.map(start_train, input_columns=['data_inputs', 'data_labels'],
#                        batched = True,
#                        batch_size=batch_size,
#                        fn_kwargs={'tokenizer': tokenizer},
#                        desc='epoch: %d' % (epoch + 1))
#         print('epoch: %d loss: %.3f' % (epoch + 1, total_loss))
#
#         # evaluate train data
#         train_eval_result = evaluate(model, tokenizer, train_data)
#         train_eval_result.append(total_loss)
#         train_history_list.append(train_eval_result)
#
#         model.save_model('model/BiLSTM-CRF-%d.bin' % (epoch + 1))
#
# if __name__ == '__main__':
#     train()