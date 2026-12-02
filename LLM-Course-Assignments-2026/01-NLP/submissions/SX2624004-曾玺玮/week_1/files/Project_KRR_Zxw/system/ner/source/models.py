import torch.nn as nn
from transformers import BertPreTrainedModel, BertModel
from torchcrf import CRF
import numpy as np

class BERT_Bilstm_CRF(BertPreTrainedModel):

    def __init__(self, config,configs, need_birnn=False, rnn_dim=128):
        super(BERT_Bilstm_CRF, self).__init__(config)

        self.bert = BertModel(config)
        # self.bert = BertModel.from_pretrained("bert-base-chinese")
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        out_dim = config.hidden_size
        self.need_birnn =need_birnn
        if need_birnn:
            self.need_birnn = need_birnn
            # 用bilstm  bert
            self.birnn = nn.LSTM(input_size=config.hidden_size, hidden_size=rnn_dim, num_layers=1, bidirectional=True,
                                  batch_first=True)
            # 用GRU
            # self.birnn = nn.GRU(input_size=config.hidden_size, hidden_size=rnn_dim, num_layers=1, bidirectional=True,
            #                     batch_first=True)
            out_dim = rnn_dim * 2
        self.need_crf = configs.need_crf
        self.hidden2tag = nn.Linear(in_features=out_dim, out_features=config.num_labels)
        self.num_slot_labels = config.num_labels
        if self.need_crf:
            self.crf = CRF(num_tags=config.num_labels, batch_first=True)

    def forward(self, input_ids, tags, token_type_ids=None, attention_mask=None):

        outputs = self.bert(input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
        sequence_output = outputs[0]
        if self.need_birnn:
            sequence_output, _ = self.birnn(sequence_output)
        sequence_output = self.dropout(sequence_output)
        emissions = self.hidden2tag(sequence_output)
        if self.need_crf:
            loss = -1 * self.crf(emissions, tags, mask=attention_mask.byte())
        else:
            slot_loss_fct = nn.CrossEntropyLoss(ignore_index=0)
            active_loss = attention_mask.view(-1) == 1
            active_logits = emissions.view(-1, self.num_slot_labels)[active_loss]
            active_labels = tags.view(-1)[active_loss]
            loss = slot_loss_fct(active_logits, active_labels)
        return loss

    def predict(self, input_ids, token_type_ids=None, attention_mask=None):

        outputs = self.bert(input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
        sequence_output = outputs[0]
        if self.need_birnn:
            sequence_output, _ = self.birnn(sequence_output)
        sequence_output = self.dropout(sequence_output)
        emissions = self.hidden2tag(sequence_output)
        if self.need_crf:
            slot_preds = self.crf.decode(emissions, attention_mask.byte())
        else:
            slot_preds = emissions.detach().cpu().numpy()
            slot_preds = np.argmax(slot_preds, axis=2).tolist()
        return slot_preds


class Roberta_Bilstm_CRF(BertPreTrainedModel):

    def __init__(self, config,configs, need_birnn=False, rnn_dim=128):
        super(Roberta_Bilstm_CRF, self).__init__(config)
        self.bert = BertModel(config)
        # self.bert = BertModel.from_pretrained("Roberta_base_chinese")
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        out_dim = config.hidden_size
        self.need_birnn =need_birnn
        if need_birnn:
            self.need_birnn = need_birnn
            self.birnn = nn.LSTM(input_size=config.hidden_size, hidden_size=rnn_dim, num_layers=1, bidirectional=True,
                                 batch_first=True)
            # 用GRU
            # self.birnn = nn.GRU(input_size=config.hidden_size, hidden_size=rnn_dim, num_layers=1, bidirectional=True,
            #                     batch_first=True)
            out_dim = rnn_dim * 2
        self.need_crf = configs.need_crf
        self.hidden2tag = nn.Linear(in_features=out_dim, out_features=config.num_labels)
        self.num_slot_labels = config.num_labels
        if self.need_crf:
            self.crf = CRF(num_tags=config.num_labels, batch_first=True)

    def forward(self, input_ids, tags, token_type_ids=None, attention_mask=None):
        outputs = self.bert(input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
        sequence_output = outputs[0]
        if self.need_birnn:
            sequence_output, _ = self.birnn(sequence_output)
        sequence_output = self.dropout(sequence_output)
        emissions = self.hidden2tag(sequence_output)
        if self.need_crf:
            loss = -1 * self.crf(emissions, tags, mask=attention_mask.byte())
        else:
            slot_loss_fct = nn.CrossEntropyLoss(ignore_index=0)
            active_loss = attention_mask.view(-1) == 1
            active_logits = emissions.view(-1, self.num_slot_labels)[active_loss]
            active_labels = tags.view(-1)[active_loss]
            loss = slot_loss_fct(active_logits, active_labels)
        return loss

    def predict(self, input_ids, token_type_ids=None, attention_mask=None):

        outputs = self.bert(input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
        sequence_output = outputs[0]
        if self.need_birnn:
            sequence_output, _ = self.birnn(sequence_output)
        sequence_output = self.dropout(sequence_output)
        emissions = self.hidden2tag(sequence_output)
        if self.need_crf:
            slot_preds = self.crf.decode(emissions, attention_mask.byte())
        else:
            slot_preds = emissions.detach().cpu().numpy()
            slot_preds = np.argmax(slot_preds, axis=2).tolist()
        return slot_preds



