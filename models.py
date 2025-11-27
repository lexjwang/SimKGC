from abc import ABC
from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn

from dataclasses import dataclass
from transformers import AutoModel, AutoConfig

from triplet_mask import construct_mask
from laplacian_hub import get_laplacian_tensor
from dict_hub import get_tokenizer


def build_model(args) -> nn.Module:
    return CustomBertModel(args)


@dataclass
class ModelOutput:
    logits: torch.tensor
    labels: torch.tensor
    inv_t: torch.tensor
    hr_vector: torch.tensor
    tail_vector: torch.tensor
    lap_logits: Optional[torch.tensor] = None
    lap_hr_vector: Optional[torch.tensor] = None
    lap_tail_vector: Optional[torch.tensor] = None


class CustomBertModel(nn.Module, ABC):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.config = AutoConfig.from_pretrained(args.pretrained_model)
        self.log_inv_t = torch.nn.Parameter(torch.tensor(1.0 / args.t).log(), requires_grad=args.finetune_t)
        self.add_margin = args.additive_margin
        self.batch_size = args.batch_size
        self.pre_batch = args.pre_batch
        num_pre_batch_vectors = max(1, self.pre_batch) * self.batch_size
        random_vector = torch.randn(num_pre_batch_vectors, self.config.hidden_size)
        self.register_buffer("pre_batch_vectors",
                             nn.functional.normalize(random_vector, dim=1),
                             persistent=False)
        self.offset = 0
        self.pre_batch_exs = [None for _ in range(num_pre_batch_vectors)]

        self.hr_bert = AutoModel.from_pretrained(args.pretrained_model)
        self.tail_bert = deepcopy(self.hr_bert)
        lap_tensor = get_laplacian_tensor()
        if lap_tensor is not None:
            self.register_buffer('laplacian_embeddings', lap_tensor)
        else:
            self.laplacian_embeddings = None
        self.laplacian_projection = None
        if self.laplacian_embeddings is not None:
            lap_dim = self.laplacian_embeddings.size(1)
            self.laplacian_projection = nn.Linear(lap_dim, self.config.hidden_size)

        tokenizer = get_tokenizer()
        self.cls_token_id = tokenizer.cls_token_id
        self.sep_token_id = tokenizer.sep_token_id
        self.pad_token_id = tokenizer.pad_token_id
        # use unused token as placeholder for Laplacian vector
        self.laplace_token_id = tokenizer.convert_tokens_to_ids('[unused99]')
        if self.laplace_token_id is None:
            self.laplace_token_id = tokenizer.unk_token_id

    def _encode(self, encoder, token_ids, mask, token_type_ids):
        outputs = encoder(input_ids=token_ids,
                          attention_mask=mask,
                          token_type_ids=token_type_ids,
                          return_dict=True)

        last_hidden_state = outputs.last_hidden_state
        cls_output = last_hidden_state[:, 0, :]
        cls_output = _pool_output(self.args.pooling, cls_output, mask, last_hidden_state)
        return cls_output

    def forward(self, hr_token_ids, hr_mask, hr_token_type_ids,
                tail_token_ids, tail_mask, tail_token_type_ids,
                head_token_ids, head_mask, head_token_type_ids,
                relation_token_ids, relation_mask,
                only_ent_embedding=False, head_entity_idx=None,
                tail_entity_idx=None, **kwargs) -> dict:
        if only_ent_embedding:
            return self.predict_ent_embedding(tail_token_ids=tail_token_ids,
                                              tail_mask=tail_mask,
                                              tail_token_type_ids=tail_token_type_ids,
                                              tail_entity_idx=tail_entity_idx)

        hr_vector = self._encode(self.hr_bert,
                                 token_ids=hr_token_ids,
                                 mask=hr_mask,
                                 token_type_ids=hr_token_type_ids)

        tail_vector = self._encode(self.tail_bert,
                                   token_ids=tail_token_ids,
                                   mask=tail_mask,
                                   token_type_ids=tail_token_type_ids)

        head_vector = self._encode(self.tail_bert,
                                   token_ids=head_token_ids,
                                   mask=head_mask,
                                   token_type_ids=head_token_type_ids)

        # DataParallel only support tensor/dict
        lap_hr_vector = None
        lap_tail_vector = None
        if self.laplacian_embeddings is not None and head_entity_idx is not None and tail_entity_idx is not None:
            lap_hr_vector = self._encode_laplacian_hr(head_entity_idx=head_entity_idx,
                                                      relation_token_ids=relation_token_ids,
                                                      relation_mask=relation_mask,
                                                      mask_device=hr_token_ids.device)
            lap_tail_vector = self._encode_laplacian_tail(tail_entity_idx=tail_entity_idx,
                                                          mask_device=tail_token_ids.device)

        return {'hr_vector': hr_vector,
                'tail_vector': tail_vector,
                'head_vector': head_vector,
                'lap_hr_vector': lap_hr_vector,
                'lap_tail_vector': lap_tail_vector}

    def compute_logits(self, output_dict: dict, batch_dict: dict) -> dict:
        hr_vector, tail_vector = output_dict['hr_vector'], output_dict['tail_vector']
        batch_size = hr_vector.size(0)
        labels = torch.arange(batch_size).to(hr_vector.device)

        logits = hr_vector.mm(tail_vector.t())
        if self.training:
            logits -= torch.zeros(logits.size()).fill_diagonal_(self.add_margin).to(logits.device)
        logits *= self.log_inv_t.exp()

        triplet_mask = batch_dict.get('triplet_mask', None)
        if triplet_mask is not None:
            logits.masked_fill_(~triplet_mask, -1e4)

        if self.pre_batch > 0 and self.training:
            pre_batch_logits = self._compute_pre_batch_logits(hr_vector, tail_vector, batch_dict)
            logits = torch.cat([logits, pre_batch_logits], dim=-1)

        if self.args.use_self_negative and self.training:
            head_vector = output_dict['head_vector']
            self_neg_logits = torch.sum(hr_vector * head_vector, dim=1) * self.log_inv_t.exp()
            self_negative_mask = batch_dict['self_negative_mask']
            self_neg_logits.masked_fill_(~self_negative_mask, -1e4)
            logits = torch.cat([logits, self_neg_logits.unsqueeze(1)], dim=-1)

        lap_logits = None
        if output_dict.get('lap_hr_vector') is not None and output_dict.get('lap_tail_vector') is not None:
            lap_hr_vector = output_dict['lap_hr_vector']
            lap_tail_vector = output_dict['lap_tail_vector']
            lap_logits = lap_hr_vector.mm(lap_tail_vector.t())
            if self.training:
                lap_logits -= torch.zeros(lap_logits.size()).fill_diagonal_(self.add_margin).to(lap_logits.device)
            lap_logits *= self.log_inv_t.exp()
            if triplet_mask is not None:
                lap_logits.masked_fill_(~triplet_mask, -1e4)

        return {'logits': logits,
                'labels': labels,
                'inv_t': self.log_inv_t.detach().exp(),
                'hr_vector': hr_vector.detach(),
                'tail_vector': tail_vector.detach(),
                'lap_logits': lap_logits,
                'lap_hr_vector': None if output_dict.get('lap_hr_vector') is None else output_dict['lap_hr_vector'].detach(),
                'lap_tail_vector': None if output_dict.get('lap_tail_vector') is None else output_dict['lap_tail_vector'].detach()}

    def _compute_pre_batch_logits(self, hr_vector: torch.tensor,
                                  tail_vector: torch.tensor,
                                  batch_dict: dict) -> torch.tensor:
        assert tail_vector.size(0) == self.batch_size
        batch_exs = batch_dict['batch_data']
        # batch_size x num_neg
        pre_batch_logits = hr_vector.mm(self.pre_batch_vectors.clone().t())
        pre_batch_logits *= self.log_inv_t.exp() * self.args.pre_batch_weight
        if self.pre_batch_exs[-1] is not None:
            pre_triplet_mask = construct_mask(batch_exs, self.pre_batch_exs).to(hr_vector.device)
            pre_batch_logits.masked_fill_(~pre_triplet_mask, -1e4)

        self.pre_batch_vectors[self.offset:(self.offset + self.batch_size)] = tail_vector.data.clone()
        self.pre_batch_exs[self.offset:(self.offset + self.batch_size)] = batch_exs
        self.offset = (self.offset + self.batch_size) % len(self.pre_batch_exs)

        return pre_batch_logits

    @torch.no_grad()
    def predict_ent_embedding(self, tail_token_ids, tail_mask, tail_token_type_ids,
                               tail_entity_idx=None, **kwargs) -> dict:
        ent_vectors = self._encode(self.tail_bert,
                                   token_ids=tail_token_ids,
                                   mask=tail_mask,
                                   token_type_ids=tail_token_type_ids)
        lap_ent = None
        if self.laplacian_embeddings is not None and tail_entity_idx is not None:
            lap_ent = self._encode_laplacian_tail(tail_entity_idx=tail_entity_idx,
                                                  mask_device=tail_token_ids.device)
        return {'ent_vectors': ent_vectors.detach(),
                'lap_ent_vectors': None if lap_ent is None else lap_ent.detach()}

    def _encode_laplacian_hr(self, head_entity_idx: torch.tensor,
                             relation_token_ids: torch.tensor,
                             relation_mask: torch.tensor,
                             mask_device) -> Optional[torch.tensor]:
        lap_vectors = self._gather_laplacian_vectors(head_entity_idx)
        if lap_vectors is None or self.laplacian_projection is None:
            return None
        input_ids, token_type_ids, attn_mask = self._build_hr_laplace_inputs(
            relation_token_ids=relation_token_ids,
            relation_mask=relation_mask,
            device=mask_device)
        word_embeddings = self.hr_bert.embeddings.word_embeddings(input_ids)
        lap_embeds = self.laplacian_projection(lap_vectors)
        word_embeddings[:, 1, :] = lap_embeds
        outputs = self.hr_bert(inputs_embeds=word_embeddings,
                               attention_mask=attn_mask,
                               token_type_ids=token_type_ids,
                               return_dict=True)
        last_hidden_state = outputs.last_hidden_state
        hr_mask = attn_mask.to(dtype=torch.uint8)
        pooled = _pool_output(self.args.pooling, last_hidden_state[:, 0, :], hr_mask, last_hidden_state)
        return pooled

    def _encode_laplacian_tail(self, tail_entity_idx: torch.tensor,
                               mask_device) -> Optional[torch.tensor]:
        lap_vectors = self._gather_laplacian_vectors(tail_entity_idx)
        if lap_vectors is None or self.laplacian_projection is None:
            return None
        input_ids, token_type_ids, attn_mask = self._build_tail_laplace_inputs(
            batch_size=lap_vectors.size(0),
            device=mask_device)
        word_embeddings = self.tail_bert.embeddings.word_embeddings(input_ids)
        lap_embeds = self.laplacian_projection(lap_vectors)
        word_embeddings[:, 1, :] = lap_embeds
        outputs = self.tail_bert(inputs_embeds=word_embeddings,
                                 attention_mask=attn_mask,
                                 token_type_ids=token_type_ids,
                                 return_dict=True)
        last_hidden_state = outputs.last_hidden_state
        tail_mask = attn_mask.to(dtype=torch.uint8)
        pooled = _pool_output(self.args.pooling, last_hidden_state[:, 0, :], tail_mask, last_hidden_state)
        return pooled

    def _build_hr_laplace_inputs(self, relation_token_ids: torch.tensor,
                                 relation_mask: torch.tensor,
                                 device) -> tuple:
        batch_size = relation_token_ids.size(0)
        seq_list = []
        type_list = []
        max_relation_tokens = max(0, self.args.max_num_tokens - 4)
        for i in range(batch_size):
            rel_len = relation_mask[i].sum().item()
            tokens = relation_token_ids[i, :int(rel_len)].tolist()
            if tokens and tokens[0] == self.cls_token_id:
                tokens = tokens[1:]
            if tokens and tokens[-1] == self.sep_token_id:
                tokens = tokens[:-1]
            if len(tokens) > max_relation_tokens:
                tokens = tokens[:max_relation_tokens]
            seq_tokens = [self.cls_token_id, self.laplace_token_id, self.sep_token_id]
            token_types = [0, 0, 0]
            seq_tokens.extend(tokens)
            token_types.extend([1] * len(tokens))
            seq_tokens.append(self.sep_token_id)
            token_types.append(1)
            seq_list.append(seq_tokens)
            type_list.append(token_types)
        max_len = max(len(seq) for seq in seq_list)
        input_ids = torch.full((batch_size, max_len), self.pad_token_id,
                               dtype=torch.long, device=device)
        token_type_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(seq_list):
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
            token_type_ids[i, :seq_len] = torch.tensor(type_list[i], dtype=torch.long, device=device)
            attn_mask[i, :seq_len] = 1
        return input_ids, token_type_ids, attn_mask

    def _build_tail_laplace_inputs(self, batch_size: int, device):
        tokens = torch.tensor([self.cls_token_id, self.laplace_token_id, self.sep_token_id],
                              dtype=torch.long, device=device)
        input_ids = tokens.unsqueeze(0).expand(batch_size, -1).clone()
        token_type_ids = torch.zeros((batch_size, 3), dtype=torch.long, device=device)
        attn_mask = torch.ones((batch_size, 3), dtype=torch.long, device=device)
        return input_ids, token_type_ids, attn_mask

    def _gather_laplacian_vectors(self, entity_indices: torch.tensor) -> Optional[torch.tensor]:
        if self.laplacian_embeddings is None or entity_indices is None:
            return None
        safe_indices = entity_indices.clone()
        safe_indices[safe_indices < 0] = 0
        safe_indices = safe_indices.to(self.laplacian_embeddings.device)
        vectors = torch.index_select(self.laplacian_embeddings, 0, safe_indices)
        mask = (entity_indices >= 0).to(vectors.dtype).unsqueeze(-1)
        vectors = vectors * mask
        vectors = nn.functional.normalize(vectors, dim=1)
        return vectors


def _pool_output(pooling: str,
                 cls_output: torch.tensor,
                 mask: torch.tensor,
                 last_hidden_state: torch.tensor) -> torch.tensor:
    if pooling == 'cls':
        output_vector = cls_output
    elif pooling == 'max':
        input_mask_expanded = mask.unsqueeze(-1).expand(last_hidden_state.size()).long()
        last_hidden_state[input_mask_expanded == 0] = -1e4
        output_vector = torch.max(last_hidden_state, 1)[0]
    elif pooling == 'mean':
        input_mask_expanded = mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-4)
        output_vector = sum_embeddings / sum_mask
    else:
        assert False, 'Unknown pooling mode: {}'.format(pooling)

    output_vector = nn.functional.normalize(output_vector, dim=1)
    return output_vector
