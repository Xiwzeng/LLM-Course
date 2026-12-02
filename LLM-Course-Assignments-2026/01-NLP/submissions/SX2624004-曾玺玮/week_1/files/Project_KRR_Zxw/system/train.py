import os
import random
import torch
from tensorboardX import SummaryWriter
from torch.utils.data import (DataLoader, SequentialSampler)
from tqdm import tqdm, trange
from transformers import AdamW, get_linear_schedule_with_warmup, BertConfig, BertTokenizer
from ner.source.conlleval import Evaluate
import ner.source.conlleval as evaluate
from ner.source.config import Config
from ner.source.models import BERT_Bilstm_CRF,Roberta_Bilstm_CRF
from ner.source.processor import NerProcessor
from ner.source.utils import MyLogger
import numpy as np

def seed_torch(seed=123):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  # 为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True



seed_torch()

if not os.path.exists(Config().log_path):
    os.makedirs(Config().log_path)

logging = MyLogger(filename=os.path.join(Config().log_path, 'train.log'))


def train():
    processor = NerProcessor()
    config = Config()
    processor.clean_output(config)
    writer = SummaryWriter(logdir=os.path.join(config.output_path, "eval"), comment="ner")
    if config.gradient_accumulation_steps < 1:
        raise ValueError("Invalid gradient_accumulation_steps parameter: {}, should be >= 1".format(
            config.gradient_accumulation_steps))
    use_gpu = torch.cuda.is_available() and config.use_gpu
    device = torch.device('cuda' if use_gpu else config.device)
    config.device = device
    n_gpu = torch.cuda.device_count()
    label_list = processor.get_labels(config=config)
    config.label_list = label_list
    num_labels = len(label_list)
    logging.info(f"loading labels successful! the size is {num_labels}, label is: {','.join(list(label_list))}")

    label2id, id2label = processor.get_label2id_id2label(config.output_path, label_list=label_list)

    if config.do_train:
        if config.model_name_or_path.split('/')[-1]=='bert-base-chinese':
            print('bert\n')
            tokenizer = BertTokenizer.from_pretrained(config.model_name_or_path,do_lower_case=config.do_lower_case)
            bert_config = BertConfig.from_pretrained(config.model_name_or_path, num_labels=num_labels)
            model = BERT_Bilstm_CRF.from_pretrained(config.model_name_or_path, config=bert_config,configs=config,need_birnn=config.need_birnn, rnn_dim=config.rnn_dim)
        else:
            print('roberta\n')
            tokenizer = BertTokenizer.from_pretrained(config.model_name_or_path,do_lower_case=config.do_lower_case)
            bert_config = BertConfig.from_pretrained(config.model_name_or_path, num_labels=num_labels)
            model = Roberta_Bilstm_CRF.from_pretrained(config.model_name_or_path, config=bert_config, configs=config,need_birnn=config.need_birnn, rnn_dim=config.rnn_dim)
        model.to(device)
        if use_gpu and n_gpu > 1:
            model = torch.nn.DataParallel(model)

        train_examples, train_features, train_data = processor.get_dataset(config, tokenizer,
                                                                           mode="train")
        train_data_loader = DataLoader(train_data, batch_size=config.train_batch_size)

        eval_examples, eval_features, eval_data = [], [], None
        if config.do_eval:
            logging.info("starting load eval data...")
            eval_examples, eval_features, eval_data = processor.get_dataset(config, tokenizer,
                                                                            mode="eval")
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
             'weight_decay': 0.01},
            {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
             'weight_decay': 0.0}
        ]
        optimizer = AdamW(optimizer_grouped_parameters, lr=config.learning_rate, eps=config.adam_epsilon)

        t_total = len(train_data_loader) // config.gradient_accumulation_steps * config.num_train_epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=config.warmup_steps,
                                                    num_training_steps=t_total)

        model.train()
        global_step, tr_loss, logging_loss, best_f1 = 0, 0.0, 0.0, 0.0
        total_list = []
        for ep in trange(int(config.num_train_epochs), desc="Epoch"):
            logging.info(f"########[Epoch: {ep}/{int(config.num_train_epochs)}]########")
            model.train()
            for step, batch in enumerate(tqdm(train_data_loader, desc="DataLoader")):
                logging.info(f"####[Step: {step}/{len(train_data_loader)}]####")

                batch = tuple(t.to(device) for t in batch)
                input_ids, token_type_ids, attention_mask, label_ids = batch
                outputs = model(input_ids, label_ids, token_type_ids, attention_mask)
                loss = outputs

                if use_gpu and n_gpu > 1:
                    loss = loss.mean()

                if config.gradient_accumulation_steps > 1:
                    loss = loss / config.gradient_accumulation_steps

                loss.backward()
                tr_loss += loss.item()
                if (step + 1) % config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    scheduler.step()
                    model.zero_grad()
                    global_step += 1

                    if config.logging_steps > 0 and global_step % config.logging_steps == 0:
                        tr_loss_avg = (tr_loss - logging_loss) / config.logging_steps
                        writer.add_scalar("Train/loss", tr_loss_avg, global_step)
                        logging_loss = tr_loss

            tr_loss = 0
            if config.do_eval:
                all_ori_tokens_eval = [f.ori_tokens for f in eval_features]
                overall, by_type = evaluate(config, eval_data, model, id2label, all_ori_tokens_eval)
                f1_score = overall.fscore
                total_list.append(f1_score)

                if f1_score > best_f1:
                    best_f1 = f1_score
                    # Take care of distributed/parallel training
                    model_to_save = model.module if hasattr(model, 'module') else model
                    model_to_save.save_pretrained(config.output_path)
                    tokenizer.save_pretrained(config.output_path)
                    torch.save(config, os.path.join(config.output_path, 'training_config.bin'))
                    torch.save(model, os.path.join(config.output_path, 'ner_model.ckpt'))
                    logging.info("training_args.bin and ner_model.ckpt save successful!")

        writer.close()

    if config.do_test:
        # tokenizer = BertTokenizer.from_pretrained(config.output_path,do_lower_case=config.do_lower_case)
        # bert_config = BertConfig.from_pretrained(config.model_name_or_path, num_labels=num_labels)
        if config.model_name_or_path.split('/')[-1]=='bert-base-chinese':
            model = BERT_Bilstm_CRF.from_pretrained(config.output_path, config=bert_config, configs=config,
                                                need_birnn=config.need_birnn, rnn_dim=config.rnn_dim)
        else:
            model = Roberta_Bilstm_CRF.from_pretrained(config.output_path, config=bert_config, configs=config,need_birnn=config.need_birnn,rnn_dim=config.rnn_dim)

        model.to(device)
        test_examples, test_features, test_data = processor.get_dataset(config, tokenizer, mode="test")
        model.eval()
        all_ori_tokens_test = [f.ori_tokens for f in test_features]
        print('======================  测试集的结果为  ===============================')
        evaluate(config, test_data, model, id2label, all_ori_tokens_test)
    # print(total_list)

def evaluate(config: Config, data, model, id2label, all_ori_tokens):
    ori_labels, pred_labels = [], []
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()
    sampler = SequentialSampler(data)
    data_loader = DataLoader(data, sampler=sampler, batch_size=config.train_batch_size)
    for b_i, (input_ids, token_type_ids, attention_mask, label_ids) in enumerate(
            tqdm(data_loader, desc="Evaluating")):
        input_ids = input_ids.to(config.device)
        attention_mask = attention_mask.to(config.device)
        token_type_ids = token_type_ids.to(config.device)
        label_ids = label_ids.to(config.device)
        with torch.no_grad():
            logits = model.predict(input_ids, token_type_ids, attention_mask)

        for l in logits:
            pred_labels.append([id2label[idx] for idx in l])

        for l in label_ids:
            ori_labels.append([id2label[idx.item()] for idx in l])

    eval_list = []
    for ori_tokens, oril, prel in zip(all_ori_tokens, ori_labels, pred_labels):
        for ot, ol, pl in zip(ori_tokens, oril, prel):
            if ot in ["[CLS]", "[SEP]"]:
                continue
            eval_list.append(f"{ot} {ol} {pl}\n")
        eval_list.append("\n")

    handel = Evaluate()
    counts = handel.evaluate(eval_list)
    handel.report(counts)

    overall, by_type = handel.metrics(counts)
    return overall, by_type

def evaluate_test(config: Config, data, model, id2label, all_ori_tokens):
    ori_labels, pred_labels = [], []
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model.eval()
    sampler = SequentialSampler(data)
    data_loader = DataLoader(data, sampler=sampler, batch_size=config.train_batch_size)
    for b_i, (input_ids, token_type_ids, attention_mask, label_ids) in enumerate(
            tqdm(data_loader, desc="Evaluating")):
        input_ids = input_ids.to(config.device)
        attention_mask = attention_mask.to(config.device)
        token_type_ids = token_type_ids.to(config.device)
        label_ids = label_ids.to(config.device)
        with torch.no_grad():
            logits = model.predict(input_ids, token_type_ids, attention_mask)

        for l in logits:
            pred_labels.append([id2label[idx] for idx in l])

        for l in label_ids:
            ori_labels.append([id2label[idx.item()] for idx in l])

    eval_list = []
    for ori_tokens, oril, prel in zip(all_ori_tokens, ori_labels, pred_labels):
        for ot, ol, pl in zip(ori_tokens, oril, prel):
            if ot in ["[CLS]", "[SEP]"]:
                continue
            eval_list.append(f"{ot} {ol} {pl}\n")
        eval_list.append("\n")
    # with open('result/bert_crf.json', 'w', encoding='utf-8') as f:
    #     f.write(json.dumps(eval_list,ensure_ascii=False))
    handel = Evaluate()
    counts = handel.evaluate(eval_list)
    handel.report(counts)

    overall, by_type = handel.metrics(counts)
    return overall, by_type


if __name__ == '__main__':
    train()
